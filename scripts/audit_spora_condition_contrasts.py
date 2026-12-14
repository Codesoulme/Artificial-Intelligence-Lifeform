"""Compare condition wording and source spans with the same addressed state machine."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import re
from time import perf_counter

from scripts.audit_spora_condition_flow import (
    classify, collect, fit, head_probabilities, load_legacy, predict, replay, summarize,
)
from scripts.audit_spora_evidence_qualification import capture
from scripts.audit_spora_layer24_opening_window import (
    FILES, MODEL, POSITIONS, AutoTokenizer, digest, extend_positions, frozen_digest,
    load_full_streamed, load_integrated_runtime, load_recurrent_replacements, store_json, torch, using,
)
from scripts.spora_condition_contrast_examples import FRESH, matched_training
from scripts.spora_condition_flow_examples import FIELDS
from spora.language_training import atomic_save
from spora.research_condition_flow import ConditionRegistry, NO_UPDATE, ScopedConditionReadout
from spora.research_condition_reply import ConditionReplyBridge
from spora.research_evidence_qualification import Assessment


DELIMITER = '\n核对事项：'
SUBCLAUSES = re.compile(r'[^，,、]+')
HAN = re.compile(r'[\u3400-\u9fff]')


def neutral_text(row):
    terms = {row['object']: '该对象', row['field']: '该条件'}
    pattern = '|'.join(re.escape(term) for term in sorted(terms, key=len, reverse=True))
    text = re.sub(pattern, lambda match: terms[match.group()], row['text'])
    return {'text': text, 'field': '该条件'}


def evidence_region(text, name, field):
    clauses = list(SUBCLAUSES.finditer(text))
    aligned = [i for i, part in enumerate(clauses) if name in part[0] and field in part[0]]
    if len(aligned) != 1:
        return 0, len(text)
    i, = aligned
    first = last = clauses[i]
    words = first[0].replace(name, '').replace(field, '')
    if len(HAN.findall(words)) < 4 and i + 1 < len(clauses):
        last = clauses[i + 1]
    return first.start(), last.end()


def collect_rows():
    rows, used = collect()
    for row in rows:
        if row['split'] == 'test':
            registry = used[row['reference'].split('/')[0]][0]
            row['object'] = registry.names[row['address'][0]]
        else:
            row['object'] = FIELDS[row['split']][int(row['reference'].split('/')[1])][0]
    fresh = {}
    for case in FRESH:
        registry = ConditionRegistry(case['names'], case['fields'])
        events = []
        if registry.address(case['query']) != (0, 0):
            raise ValueError('A held-out query must resolve its own address')
        for turn, (tick, text, expected) in enumerate(case['turns']):
            labels = {(name, field): int(label) for name, field, label in expected}
            scoped = registry.clauses(text)
            if labels.keys() - {item.address for item in scoped}:
                raise ValueError('A held-out observation has no addressed clause')
            indices = []
            for item in scoped:
                indices.append(len(rows))
                rows.append({'split': 'fresh', **asdict(item), 'object': registry.names[item.address[0]],
                             'label': labels.get(item.address, NO_UPDATE),
                             'reference': f'{case["name"]}/{turn}/{len(indices)}'})
            events.append((tick, text, indices, tuple(labels.items())))
        fresh[case['name']] = registry, case['query'], events
    rows.extend(matched_training())
    for row in rows:
        if row['field'] not in row['text'] or row['object'] not in row['text']:
            raise ValueError('The contrast data contains a clause without its literal arguments')
    train = {row['text'] for row in rows if row['split'] == 'train'}
    if train & {row['text'] for row in rows if row['split'] in ('test', 'fresh')}:
        raise ValueError('A held-out text was seen in training')
    return rows, {'diagnostic': used, 'fresh': fresh}


def encode_views(base, tokenizer, rows, *, neutral=False):
    rendered = [neutral_text(row) if neutral else row for row in rows]
    encoded = [row['text'] + DELIMITER + row['field'] for row in rendered]
    index = {text: i for i, text in enumerate(dict.fromkeys(encoded))}
    states, _, offsets = capture(base, tokenizer, [{'text': text} for text in index])
    whole, spans = [], []
    for index_row, (text, row) in enumerate(zip(encoded, rendered, strict=True)):
        i = index[text]
        tokens, mapping = states[i], offsets[i]
        source = [k for k, (left, right) in enumerate(mapping) if left < len(row['text']) and right > left]
        query = [k for k, (left, right) in enumerate(mapping)
                 if right > len(row['text']) + len(DELIMITER) and right > left]
        if not source or not query:
            raise ValueError('A clause has no encoded text or condition query')
        whole.append(torch.cat((tokens[source].mean(0), tokens[query[-1]])))
        if not neutral:
            name, field = rows[index_row]['object'], row['field']
            begin, end = evidence_region(row['text'], name, field)
            omit = [m.span() for term in (name, field) for m in re.finditer(re.escape(term), row['text'])]
            kept = [k for k in source if mapping[k][0] < end and mapping[k][1] > begin
                    and not any(mapping[k][0] < right and mapping[k][1] > left for left, right in omit)]
            spans.append(torch.cat((tokens[kept or source].mean(0), tokens[query[-1]])))
    if neutral:
        return torch.stack(whole)
    return torch.stack(whole), torch.stack(spans)


def stage_summary(details, trials, split):
    tested = [dict(row, split='test') for row in details if row['split'] == split]
    stats = summarize(tested, trials)
    states = Counter(row['label'] for row in tested)
    correct = Counter(row['label'] for row in tested if row['predicted'] == row['label'])
    steps = [step for record in trials.values() for step in record if step['target'] == 'VERIFIED']
    stats.update(verified_clauses=[correct[int(Assessment.VERIFIED)], states[int(Assessment.VERIFIED)]],
                 verified_replies=[sum(step['reply_matches'] for step in steps), len(steps)])
    return stats


def main(args):
    start = perf_counter()
    torch.set_num_threads(2)
    rows, all_flows = collect_rows()
    model_files = (args.checkpoint, *(MODEL / name for name in FILES),
                   *(args.layer22 / name for name in ('comparison.json', 'attention.pt')))
    evidence_report = args.evidence / 'result.json'
    writer_report = args.previous / 'result.json'
    bridge_report = args.bridge / 'result.json'
    prior, previous, bridge_meta = (json.loads(path.read_text(encoding='utf-8'))
                                    for path in (evidence_report, writer_report, bridge_report))
    legacy = next(args.evidence / name for name in prior['heads'] if name.startswith('direct_scoped-'))
    writer_weights = args.previous / 'writer-factored.pt'
    bridge_weights = args.bridge / 'bridge-position_control.pt'
    paths = (*model_files, legacy, writer_weights, bridge_weights, evidence_report, writer_report, bridge_report,
             Path(__file__), Path('scripts/spora_condition_contrast_examples.py'),
             Path('scripts/spora_condition_flow_examples.py'), Path('scripts/audit_spora_condition_flow.py'),
             Path('spora/research_condition_flow.py'), Path('spora/research_condition_reply.py'))
    sources = {path: digest(path) for path in paths}
    pinned = {Path(path).resolve(): sha for path, sha in previous['sources'].items()}
    if any(pinned.get(path.resolve()) != sources[path] for path in (
            *model_files, Path('scripts/audit_spora_condition_flow.py'),
            Path('spora/research_condition_flow.py'), Path('spora/research_condition_reply.py'))):
        raise ValueError('Model, state writer, or reply code differ from the previous replay')
    if (sources[writer_weights] != previous['factored_writer_sha256']
            or sources[bridge_weights] != bridge_meta['weights_sha256']
            or sources[legacy] != prior['heads'][legacy.name]):
        raise ValueError('An upstream weight file changed')
    args.output.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    base = load_full_streamed(stage_output_projection=True)
    rotary = base.model.rotary_emb
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    if decoder.position_table_max_position < POSITIONS:
        extend_positions(decoder, rotary, POSITIONS)
    layers = load_recurrent_replacements(decoder, (args.layer22,), sources[args.checkpoint])
    if tuple(layers) != (22,):
        raise ValueError('Expected the layer-22 candidate')
    identity = frozen_digest(runtime.organism, runtime.state)
    if any(identity != record['individual_sha256'] for record in (prior, previous, bridge_meta)):
        raise ValueError('The frozen individual changed')
    config = torch.load(bridge_weights, map_location='cpu', weights_only=True)
    bridge = ConditionReplyBridge(base.config.hidden_size, use_query=config['use_query'],
                                  positions=config['positions']).to(base.device)
    bridge.load_state_dict(config['weights'])
    bridge.eval().requires_grad_(False)
    base.lm_head.to(base.device)
    with using(layers, 'recurrent'):
        full, scope = encode_views(base, tokenizer, rows)
        neutral = encode_views(base, tokenizer, rows, neutral=True)
        teacher, = load_legacy(full.shape[-1], [legacy])
        old = ScopedConditionReadout(full.shape[-1], factored=True)
        old.load_state_dict(torch.load(writer_weights, map_location='cpu', weights_only=True))
        with torch.inference_mode():
            outputs = {'previous': head_probabilities(old, full)}
        weights = {}
        for view, features in (('full', full), ('neutral', neutral), ('span', scope)):
            target = args.output / f'writer-{view}.pt'
            outputs[view] = fit(rows, features, teacher, target, factored=True)
            weights[view] = digest(target)
        results, generations, snapshots = {}, {}, {}
        with torch.inference_mode():
            for view, values in outputs.items():
                guesses = predict(values, 0.)
                details = classify(rows, guesses, values)
                results[view], snapshots[view] = {}, {}
                for group, flows in all_flows.items():
                    trials, buffers = {}, {}
                    for name, flow in flows.items():
                        trials[name], buffers[name] = replay(decoder, tokenizer, bridge, flow, rows, guesses, generations)
                    split = 'test' if group == 'diagnostic' else group
                    summary = stage_summary(details, trials, split)
                    results[view][group] = summary
                    snapshots[view][group] = buffers
                    print(view, group, summary, flush=True)
                    store_json(args.output / f'{view}-{group}.json', {
                        'summary': summary, 'trials': trials, 'rows': [row for row in details if row['split'] == split],
                    })
    state_path = args.output / 'states.pt'
    atomic_save(snapshots, state_path)
    reloaded = torch.load(state_path, map_location='cpu', weights_only=True)
    if any(not torch.equal(tensor, reloaded[view][group][name][field])
           for view, groups in snapshots.items() for group, flows in groups.items()
           for name, buffers in flows.items() for field, tensor in buffers.items()):
        raise ValueError('The saved working condition state changed')
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != sha for path, sha in sources.items()):
        raise ValueError('The original individual or an input changed')
    store_json(args.output / 'result.json', {
        'summary': results, 'writer_hashes': weights, 'state_sha256': digest(state_path),
        'data_counts': dict(Counter(row['split'] for row in rows)), 'individual_sha256': identity,
        'generated_replies': len(generations), 'seconds': perf_counter() - start,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(), 'sources': {str(path): sha for path, sha in sources.items()},
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'layer22', 'bridge', 'evidence', 'previous', 'output'):
        parser.add_argument(key, type=Path)
    main(parser.parse_args())
