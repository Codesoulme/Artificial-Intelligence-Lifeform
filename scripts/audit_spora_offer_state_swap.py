"""Swap the final-position residual between position-matched confirmation and cancellation prompts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from scripts.audit_spora_offer_backbones import FIRST, HOLD, MODEL, FILES, AutoTokenizer, prepare, torch
from scripts.audit_spora_recurrent_query_binding import capture, patched
from scripts.benchmark_spora_recurrent_dialogue import extend_positions, using
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.train_spora_recurrent_counterfactual import store_json
from spora.integrated_checkpoint import load_integrated_runtime
from spora.language_training import frozen_digest
from spora.research_recurrent_decode import load_recurrent_replacements
from scripts.audit_spora_fresh_dialogue import digest


SWAP_LAYERS = (18, 19, 21, 22, 27)
ORDER_CONTROLS = (22, 27)


def prepare_pairs(data, alignment, tokenizer):
    families = json.loads(data.read_text(encoding='utf-8'))
    matched = json.loads(alignment.read_text(encoding='utf-8'))
    if set(matched) != {family['family'] for family in families}:
        raise ValueError('The position-matched cancellations must cover the original families')
    for family in families:
        cancel = next(variant for variant in family['variants'] if variant['kind'] == 'cancel')
        cancel['user'] = matched[family['family']]
    with TemporaryDirectory(prefix='spora-offer-swap-') as directory:
        derived = Path(directory) / 'position-matched.json'
        derived.write_text(json.dumps(families, ensure_ascii=False), encoding='utf-8')
        prepared, labels = prepare(derived, tokenizer)
    pairs = defaultdict(dict)
    for row in prepared:
        if row['kind'] in ('confirm_first', 'cancel'):
            for order, view in enumerate(row['views']):
                pairs[row['family']][row['gold'], order] = view
    expected = {(action, order) for action in (FIRST, HOLD) for order in range(2)}
    for name, views in pairs.items():
        if set(views) != expected or len({len(view['tokens']) for view in views.values()}) != 1:
            raise ValueError(f'Expected four equal-length views in {name}')
        if len({tuple(view['tokens'][-8:]) for view in views.values()}) != 1:
            raise ValueError(f'Answer boundary differs in {name}')
    return pairs, labels


def final_scores(decoder, ids):
    model = decoder.base
    tokens = torch.tensor([ids], device=model.device)
    hidden = model.model(input_ids=tokens, use_cache=True).last_hidden_state[:, -1]
    return model.lm_head(hidden)[0].float()


def decision(scores, view, labels):
    choices = scores[labels]
    if not bool(torch.isfinite(choices).all()):
        raise ValueError('Non-finite choice scores')
    order = view['order']
    aligned = dict(zip(order, choices.tolist(), strict=True))
    return {'margin': aligned[FIRST] - aligned[HOLD], 'choice': order[int(choices.argmax())],
            'option_logits': choices.tolist(), 'top_token': int(scores.argmax())}


def evaluate(decoder, pairs, labels, mode):
    sites = {index: (decoder.base.model.layers[index], None) for index in SWAP_LAYERS}
    results, self_checks = [], 0
    for group_index, (name, prompts) in enumerate(pairs.items()):
        states = {key: capture(decoder, sites, view['tokens'], score=final_scores) for key, view in prompts.items()}
        readings = {key: decision(states[key][0], view, labels) for key, view in prompts.items()}
        if group_index == 0:
            key = FIRST, 0
            original, vectors = states[key]
            for layer, site in sites.items():
                repeated = patched(decoder, site, prompts[key]['tokens'], vectors[layer], score=final_scores)
                if not torch.equal(repeated, original):
                    raise ValueError(f'Self-transfer changed full-vocabulary scores at {layer}')
                self_checks += 1
        for (gold, order), view in prompts.items():
            donor_gold = HOLD if gold == FIRST else FIRST
            donor = donor_gold, order
            order_donor = gold, 1 - order
            row = {'family': name, 'gold': gold, 'order': order, 'position': len(view['tokens']) - 1,
                   'baseline': readings[gold, order], 'donor': readings[donor],
                   'order_donor': readings[order_donor], 'patches': {}}
            for layer, site in sites.items():
                _, transfer = states[donor]
                swapped = patched(decoder, site, view['tokens'], transfer[layer], score=final_scores)
                changes = {'opposite_intent': decision(swapped, view, labels)}
                if layer in ORDER_CONTROLS:
                    _, control = states[order_donor]
                    swapped = patched(decoder, site, view['tokens'], control[layer], score=final_scores)
                    changes['opposite_order'] = decision(swapped, view, labels)
                row['patches'][layer] = changes
            results.append(row)
        print(f'{mode} matched family {name}', flush=True)
    return results, self_checks


def summarize(rows, pairs):
    grounded = [row for row in rows if row['baseline']['choice'] == row['gold']
                and row['donor']['choice'] == (HOLD if row['gold'] == FIRST else FIRST)]
    stats = {}
    for layer in SWAP_LAYERS:
        deltas, order_deltas = [], []
        follows = grounded_follows = 0
        for row in rows:
            direction = 1 if row['gold'] == HOLD else -1
            swapped = row['patches'][layer]['opposite_intent']
            deltas.append(direction * (swapped['margin'] - row['baseline']['margin']))
            target = FIRST if row['gold'] == HOLD else HOLD
            follows += swapped['choice'] == target and row['baseline']['choice'] != target
            grounded_follows += row in grounded and swapped['choice'] == target
            if layer in ORDER_CONTROLS:
                views = pairs[row['family']]
                recipient_order = views[row['gold'], row['order']]['order']
                donor_order = views[row['gold'], 1 - row['order']]['order']
                recipient_label = recipient_order.index(row['gold'])
                donor_label = donor_order.index(row['gold'])
                new = row['patches'][layer]['opposite_order']['option_logits']
                old = row['baseline']['option_logits']
                order_deltas.append((new[donor_label] - new[recipient_label])
                                    - (old[donor_label] - old[recipient_label]))
        stats[layer] = {'intent_median_delta': median(deltas), 'intent_direction_improved': sum(d > 0 for d in deltas),
                        'changed_to_target': follows, 'grounded_transfer': grounded_follows}
        if order_deltas:
            stats[layer]['donor_label_median_delta'] = median(order_deltas)
            stats[layer]['donor_label_direction_improved'] = sum(d > 0 for d in order_deltas)
    return {'inputs': len(rows), 'baseline_correct': sum(row['baseline']['choice'] == row['gold'] for row in rows),
            'grounded_inputs': len(grounded), 'by_layer': stats}


@torch.inference_mode()
def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    began = perf_counter()
    shared = Path(__file__).with_name('audit_spora_recurrent_query_binding.py')
    prepare_source = Path(__file__).with_name('audit_spora_offer_backbones.py')
    paths = (args.data, args.alignment, Path(__file__), shared, prepare_source, args.checkpoint,
             *(MODEL / name for name in FILES),
             *(directory / name for directory in args.candidates for name in ('attention.pt', 'comparison.json')))
    sources = {path: digest(path) for path in paths}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    pairs, labels = prepare_pairs(args.data, args.alignment, tokenizer)
    longest = max(len(view['tokens']) for group in pairs.values() for view in group.values())
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < longest:
        extend_positions(decoder, rotary, longest)
    replacements = load_recurrent_replacements(decoder, args.candidates, sources[args.checkpoint])
    if tuple(replacements) != (19, 22) or len(base.model.layers) - 1 != SWAP_LAYERS[-1]:
        raise ValueError('Expected the established two-layer recurrent layout and final layer')
    individual = frozen_digest(runtime.organism, runtime.state)
    torch.cuda.empty_cache()
    base.lm_head.to(base.device)
    arms = {}
    for mode in ('parent', 'recurrent'):
        with using(replacements, mode):
            rows, self_checks = evaluate(decoder, pairs, labels, mode)
        summary = summarize(rows, pairs)
        print(mode, summary, flush=True)
        arms[mode] = {'rows': rows, 'summary': summary, 'self_checks': self_checks}
    if (frozen_digest(runtime.organism, runtime.state) != individual
            or any(digest(path) != value for path, value in sources.items())):
        raise ValueError('A source file or the reconstructed individual changed during the audit')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    store_json(args.output, {'arms': arms, 'layers': SWAP_LAYERS, 'order_control_layers': ORDER_CONTROLS,
                             'positions': {name: len(next(iter(group.values()))['tokens']) for name, group in pairs.items()},
                             'labels': labels, 'individual_sha256': individual,
                             'sources': {str(path): sha for path, sha in sources.items()},
                             'seconds': perf_counter() - began, 'peak_bytes': torch.cuda.max_memory_allocated()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('alignment', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('candidates', nargs=2, type=Path)
    main(parser.parse_args())
