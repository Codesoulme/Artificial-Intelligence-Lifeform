"""Two-process transfer test for a frozen reader on new synthetic timelines."""

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_revision_pointer as reader
from scripts import run_spora_revision_pairs as suite
from scripts.run_spora_revision_pairs import file_sha256, journal_path, read, save


DATA = ROOT / 'data/spora-revision-pointer-transfer-v1.json'
DEV = ROOT / 'runs/research/spora-revision-pointer-dev-v1-20261214'
PINS = {
    DATA: 'd6fce13209b2847179ca45266fffabc997dd08a7ed4b66a203520341680fa4fe',
    Path(reader.__file__): '021b11964d5d489e89e86126e4ca8da01ccd0ac3f30be67396c453664fe41f85',
    DEV / 'result.json': 'f93eef4e157761fb08b1643db7693e49ead04db033234944a91abaa5831c41e5',
    DEV / 'answers.jsonl': 'cdbd33c9de24a18879b234ec3a4c9ca7b90203cbdb65fe79256ff66b073ef663',
}
SETTINGS = {**suite.PROBE_SETTINGS, 'structural_evidence_copy': False}
ARMS = ('native', 'pointer')


def bindings():
    if any(file_sha256(p) != h for p, h in PINS.items()):
        raise ValueError('Transfer source changed')
    sources = reader.verify_sources()
    if sources != read(DEV / 'result.json')['inputs']:
        raise ValueError('Reader differs from development')
    paths = (Path(__file__), ROOT / 'scripts/prepare_spora_growth_blind.py',
             ROOT / 'scripts/run_spora_growth_structural_case_suite.py', *PINS)
    return sources | suite.bindings() | {str(p): file_sha256(p) for p in paths}


def matrix(data):
    rows = list(suite.probes(data))
    for key, name, _, jobs in data['people']:
        rows.append({'key': key, 'name': name, 'question': data['single'].format(name=name), 'single': jobs[1]})
    old = read(suite.CASES)
    previous = json.dumps([old[s] for s in suite.SPLITS] + [read(suite.SOURCE)], ensure_ascii=False)
    terms = [v for _, name, homes, jobs in data['people'] for v in [name, *homes, *jobs]]
    if (len(set(terms)) != 28 or any(t in previous for t in terms)
            or any(pattern in previous for _, pattern, *_ in data['pairs'] + data['controls'])
            or len({r['question'] for r in rows}) != 52 or sum('values' in r for r in rows) != 24):
        raise ValueError('Overlapping or incomplete transfer matrix')
    return rows


def prepare(output):
    inputs = bindings()
    data = read(DATA)
    matrix(data)
    output.mkdir(exist_ok=False)
    profile = output / 'isolated.pt'
    shutil.copyfile(DATA, output / 'cases.json')
    shutil.copyfile(suite.PARENT_PROFILE, profile)
    shutil.copyfile(suite.PARENT_JOURNAL, journal_path(profile))
    chat = suite.load_chat(profile)
    reader.load_pointer(chat, data)
    with (output / 'writes.jsonl').open('x', encoding='utf-8') as stream:
        for event in suite.exposures(data):
            result = suite.ingest_explicit_change(chat, *event)
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
    if inputs != bindings() or chat.state.structured_text.revision != 27:
        raise ValueError('Source drift or missing writes')
    save(output / 'manifest.json', {'inputs': inputs, 'journal': file_sha256(journal_path(profile)),
         'writes': file_sha256(output / 'writes.jsonl'), 'synthetic': True})
    print('Prepared 24 interleaved updates', flush=True)


def verified_events(output, profile, data, inputs):
    manifest = read(output / 'manifest.json')
    base = suite.FROZEN[suite.PARENT_PROFILE]
    history = suite.load_journal(journal_path(profile), base)
    events = [entry['event'] for entry in history['events']]
    actual = [(e['entity'], e['relation'], e['identity_text'], e['fact_text'], e['replace_existing'])
              for e in events[3:]]
    if (inputs != manifest['inputs'] or file_sha256(profile) != base or file_sha256(output / 'cases.json') != PINS[DATA]
            or file_sha256(output / 'writes.jsonl') != manifest['writes'] or history['digest'] != manifest['journal']
            or history['events'][:3] != suite.load_journal(suite.PARENT_JOURNAL, base)['events']
            or actual != list(suite.exposures(data)) or any(e['minimum_write_strength'] != .20
            or e.get('novelty_basis') != 'fact_content_v1' or e['replace_existing'] != e['retain_previous']
            for e in events[3:])):
        raise ValueError('Source or timeline mismatch')
    return events


def generate(chat, head, question, arm):
    chat.free_history.clear()
    start = time.perf_counter()
    if arm == 'pointer':
        row = reader.answer(chat, head, question, arm)
        if row['route'] != 'unchanged':
            return row
    # Observe the real generation tail without changing decoding or inferring EOS from text length.
    tokens = []
    generate_base = chat.base.generate

    def observe(**kwargs):
        output = generate_base(**kwargs)
        tokens.extend(output[0, kwargs['input_ids'].shape[1]:].tolist())
        return output

    with patch.object(chat.base, 'generate', observe):
        result = chat.free_answer_with_structured_memory(question, revision_lookup=True,
                                                       revision_pairs=True, **SETTINGS)
    if not tokens or result['record_experience']:
        raise ValueError('Missing generation or unexpected experience')
    evidence = result['structural_evidence'] or result['structural_miss']
    if arm == 'pointer' and evidence != row['evidence']:
        raise ValueError('Fallback evidence drift')
    return {'route': 'native' if arm == 'native' else 'fallback', 'evidence': evidence,
            'ms': 1000 * (time.perf_counter() - start), 'result': {'answer': result['answer'],
            'token_ids': tokens, 'ended': tokens[-1] == chat.tokenizer.eos_token_id}}


def score(probe, text, people):
    metrics = suite.lexical(probe, text)
    other = [v for key, name, homes, jobs in people if key != probe['key'] for v in [name, *homes, *jobs]]
    metrics['foreign'] = any(v in text for v in other)
    metrics['ordered_once'] &= not metrics['foreign']
    a, b = probe['values']
    prefix = '住在' if probe['field'] == 'residence' else '职业是'
    metrics['joined'] = any(x + link + y in text for x, y in ((a, b), (b, a)) for link in ('', prefix))
    return metrics


def selection(probe, evidence, events):
    if 'single' not in probe:
        return suite.evaluate_read(probe, evidence, events)
    return bool(evidence and evidence.get('kind') == 'structured_memory_answer'
                and evidence['key'] == probe['key'] and evidence['identity_text'] == probe['name']
                and evidence['relation_label'] == 'occupation' and evidence['local_version'] == 2
                and evidence['fact_text'] == '职业是' + probe['single'])


def summarize(rows, regression, gates):
    positive = [r for r in rows if 'values' in r['probe']]
    controls = [r for r in rows if 'values' not in r['probe']]
    summary = {'selected': sum(r['correct'] for r in positive), 'controls': sum(r['correct'] for r in controls),
               'legacy_loss': sum(not r['unchanged'] for r in regression),
               'fallback_changes': sum(r['pointer']['route'] != 'fallback' or r['native']['result'] != r['pointer']['result']
                                       for r in controls)}
    for arm in ARMS:
        stats = {k: sum(r[arm][k] for r in positive) for k in ('both', 'ordered_once', 'extra', 'foreign', 'joined')}
        stats['ended'] = sum(r[arm]['result']['ended'] for r in positive)
        stats['p95_ms'] = suite.p95([r[arm]['ms'] for r in positive])
        stats['fallback_p95_ms'] = suite.p95([r[arm]['ms'] for r in controls])
        summary[arm] = stats
    p = summary['pointer']
    summary['screen_pass'] = (summary['selected'] >= gates['selection'] * len(positive)
        and len(controls) - summary['controls'] <= gates['false_reads']
        and all(summary[k] <= gates[k] for k in ('legacy_loss', 'fallback_changes'))
        and p['ordered_once'] >= gates['ordered_generation'] * len(positive)
        and p['extra'] + p['foreign'] <= gates['contamination'] and p['p95_ms'] <= gates['p95_ms'])
    return summary


def evaluate(output):
    import torch

    inputs = bindings()
    data = read(DATA)
    profile = output / 'isolated.pt'
    events = verified_events(output, profile, data, inputs)
    destination = output / 'evaluation'
    destination.mkdir(exist_ok=False)
    chat = suite.load_chat(profile)
    head = reader.load_pointer(chat, data)
    checks = suite.replay_checks(chat, profile)
    regression = suite.regressions(chat, data)
    save(destination / 'replay.json', {'checks': checks, 'regression': regression})
    if len(checks) != 27 or not all(c['passed'] for c in checks) or len(regression) != 52:
        raise ValueError('Incomplete replay or regression matrix')
    rows, expected, groups = [], {}, {a: {} for a in ARMS}
    torch.cuda.reset_peak_memory_stats()
    with (destination / 'answers.jsonl').open('x', encoding='utf-8') as stream:
        for i, probe in enumerate(matrix(data)):
            key = ('transfer', i)
            expected[key] = ({'entity_key': probe['key']}, probe)
            row = {'probe': probe}
            for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
                result = generate(chat, head, probe['question'], arm)
                if 'values' in probe:
                    result.update(score(probe, result['result']['answer'], data['people']))
                row[arm] = groups[arm][key] = result
            evidence = row['pointer']['evidence']
            row['correct'] = evidence == row['native']['evidence'] and selection(probe, evidence, events)
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            print(i + 1, row['correct'], row['pointer'].get('ordered_once'), flush=True)
    if verified_events(output, profile, data, bindings()) != events:
        raise ValueError('Timeline changed during evaluation')
    summary = summarize(rows, regression, data['gates'])
    digests = {p.name: file_sha256(p) for p in (output / 'manifest.json', destination / 'answers.jsonl',
                                                destination / 'replay.json')}
    pairs, mapping = suite.anonymize(expected, groups, events)
    suite.write_review(destination / 'review', digests, pairs, mapping)
    save(destination / 'result.json', {'summary': summary, 'artifacts': digests, 'settings': SETTINGS,
         'peak_gpu_bytes': torch.cuda.max_memory_allocated(), 'memory_fraction': .95, 'synthetic': True,
         'reviewed': False, 'publishable': False, 'review_criteria': data['review'], 'gates': data['gates']})
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('prepare', 'evaluate'))
    args = parser.parse_args()
    (prepare if args.stage == 'prepare' else evaluate)(args.output.resolve())
