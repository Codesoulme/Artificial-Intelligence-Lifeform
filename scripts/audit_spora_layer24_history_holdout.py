"""Compare bounded and dense opening attention on new CrossWOZ scenarios."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from scripts.audit_spora_field_evidence_distance import BALANCED_ORDERS, REVISIONS, candidates, data, prepare
from scripts.audit_spora_layer24_neighbor_keys import (
    EARLY, OLD_BUDGET, RECENT, attention_block, bounded_reply,
)
from scripts.audit_spora_layer24_opening_window import (
    BUDGET, FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions, frozen_digest,
    grade, improvements, load_full_streamed, load_integrated_runtime, load_recurrent_replacements,
    reply, restored_reply, revision_metrics, store_json, torch, using,
)


ORDERS = {name: BALANCED_ORDERS[name] for name in ('both_near', 'a_far', 'both_far_reversed')}
CONDITIONS = ('layer22', 'recurrent', 'dense_opening', 'spaced', 'neighbor')


def heldout_cases(args):
    # Split and previous evaluations are excluded before model construction or generation.
    test = data(args.test, 'test')
    previous = {revision[0] for revision in REVISIONS}
    for reference in args.previous_cases:
        rows = json.loads(reference.read_text(encoding='utf-8'))['cases']
        previous.update(row['dialogue'] for row in rows)
    excluded = previous | (data(args.train, 'train').keys() | data(args.validation, 'val').keys())
    return [row for domain, dual in (('餐馆', False), ('餐馆', True), ('酒店', False), ('景点', False))
            for row in candidates(test, dual=dual, excluded=excluded, limit=1 if domain == '餐馆' else 2,
                                  only_domain=domain)]


@torch.inference_mode()
def main(args):
    start = perf_counter()
    torch.set_num_threads(2)
    model_paths = (args.checkpoint, *(MODEL / name for name in FILES),
                   *(directory / name for directory in (args.layer22, args.layer24)
                     for name in ('attention.pt', 'comparison.json')))
    paths = (Path(__file__), args.test, args.train, args.validation, args.prior, *args.previous_cases,
             *model_paths, *(Path('scripts') / name for name in (
                 'audit_spora_layer24_neighbor_keys.py', 'audit_spora_layer24_opening_window.py',
                 'audit_spora_layer24_revision_trace.py', 'audit_spora_field_evidence_distance.py')))
    sources = {path: digest(path) for path in paths}
    prior = json.loads(args.prior.read_text(encoding='utf-8'))
    previous = {Path(path).resolve(): sha for path, sha in prior['sources'].items()}
    if any(previous.get(path.resolve()) != sources[path] for path in model_paths):
        raise ValueError('Held-out model differs from the pilot')
    if (prior['recent'], prior['old_budget'], prior['opening_queries']) != (RECENT, OLD_BUDGET, EARLY):
        raise ValueError('Held-out retention budget differs from the pilot')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    cases = heldout_cases(args)
    prepared = prepare(tokenizer, cases, ORDERS)
    args.output.mkdir(parents=True, exist_ok=False)
    store_json(args.output / 'cases.json', {'cases': cases, 'orders': ORDERS,
               'prompt_lengths': [[len(item[-1]) for item in case] for case in prepared]})
    print('held-out scenarios', [(case['dialogue'], case['domain'], case['fields']) for case in cases], flush=True)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    layers = load_recurrent_replacements(decoder, (args.layer22, args.layer24), sources[args.checkpoint])
    if tuple(layers) != (22, 24):
        raise ValueError('Expected the audited layer-22 and layer-24 replacements')
    identity = frozen_digest(runtime.organism, runtime.state)
    if identity != prior['individual_sha256']:
        raise ValueError('Held-out evaluation loaded a different individual')
    anchor = attention_block(decoder, 23).self_attn
    base.lm_head.to(base.device)
    torch.cuda.empty_cache()
    results = {}
    for condition in CONDITIONS:
        configured = {22: layers[22]} if condition == 'layer22' else layers
        rows = []
        with using(configured, 'recurrent'):
            for case, prompts in zip(cases, prepared, strict=True):
                outputs = {}
                for order, history, question, ids in prompts:
                    if condition in ('layer22', 'recurrent'):
                        answer = reply(decoder, tokenizer, history, question, device='cuda', deepseek=True,
                                       limit=BUDGET, eos=[tokenizer.eos_token_id], expected_prompt=ids)
                        output = {**answer, 'score': grade(answer, case)}
                    else:
                        trial = {'case': case, 'history': history, 'question': question, 'ids': ids}
                        if condition == 'dense_opening':
                            output = restored_reply(decoder, tokenizer, layers[24][1], trial, 'full')
                        else:
                            output = bounded_reply(decoder, tokenizer, anchor, layers[24][1], trial, condition)
                    outputs[order] = output
                rows.append({'case': case, 'outputs': outputs})
        results[condition] = rows
        summary = revision_metrics(rows)
        store_json(args.output / f'{condition}.json', {'rows': rows, 'summary': summary})
        print(condition, summary['total'], flush=True)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('Frozen source files or individual changed')
    store_json(args.output / 'result.json', {
        'summary': {condition: revision_metrics(rows) for condition, rows in results.items()},
        'neighbor_vs_spaced': improvements(results['spaced'], results['neighbor']),
        'vs_layer22': {condition: improvements(results['layer22'], results[condition])
                       for condition in CONDITIONS[1:]},
        'neighbor_vs_dense_opening': improvements(results['dense_opening'], results['neighbor']),
        'individual_sha256': identity, 'sources': {str(path): sha for path, sha in sources.items()},
        'seconds': perf_counter() - start, 'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'layer24', 'test', 'train', 'validation', 'prior', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--previous-cases', type=Path, nargs='+', required=True)
    main(parser.parse_args())
