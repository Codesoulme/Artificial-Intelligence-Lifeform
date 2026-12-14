"""Frozen three-way comparison; preserve raw observations and replay only admitted versions."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / 'runs/spora-numerals-deps-v1'
sys.path[:0] = [str(ROOT), str(DEPS)]

from scripts import audit_spora_admission_replay as replay
from scripts import audit_spora_admission_probe as probe
from scripts import run_spora_revision_pairs as suite
from scripts.run_spora_revision_pairs import file_sha256, journal_path, read, save
from spora.research_address_coordinates import coordinate_signal
from spora.research_relation_admission import AdmissionTrace
from spora.research_revision_ledger import read_ledger_segment, write_ledger_segment


DATA = ROOT / 'data/spora-revision-coordinate-v1.json'
DATA_SHA = '5db7e64197d55354f10faea0e5d0cc0ee0b519b185f212f02e07d2167bb6e26d'
ARMS = ('distance', 'prototype', 'combined')


def inputs():
    from importlib.metadata import version
    import cn2an
    import proces

    if file_sha256(DATA) != DATA_SHA or replay.bindings() != read(
            ROOT / 'runs/research/spora-admission-replay-v1-20261214/manifest.json')['inputs']:
        raise ValueError('Coordinate or replay source drift')
    for module, expected in ((cn2an, '0.5.24'), (proces, '0.1.7')):
        if version(module.__name__) != expected or not Path(module.__file__).resolve().is_relative_to(DEPS.resolve()):
            raise ValueError('Unexpected numeral dependency')
    paths = [DATA, Path(__file__), ROOT / 'spora/research_address_coordinates.py',
             ROOT / 'requirements-spora-coordinate.txt', replay.SOURCE / 'prototype.pt']
    for package in ('cn2an', 'proces'):
        paths.extend(sorted((DEPS / package).rglob('*.py')))
    return replay.bindings() | {str(p): file_sha256(p) for p in paths}


def matrix():
    old = replay.signals()
    rows = [('regression', r['field'], r['before'], r['after'], r['label'], r['prediction']) for r in old]
    used = {s for _, _, a, b, _ in probe.signal.cases() for s in (a, b)}
    used.update(s for _, _, a, b, _, _ in rows for s in (a, b))
    fresh = read(DATA)['cases']
    values = {v for _, a, b, _ in fresh for v in (a, b)}
    if (len(rows) != 24 or len(fresh) != 48 or len(values) != 96 or used & values or
            Counter(label for _, _, _, label in fresh) != {'change': 22, 'alias': 16, 'uncertain': 10}):
        raise ValueError('Overlapping or incomplete coordinate set')
    rows.extend((group, 'occupation' if group == 'job' else 'residence', a, b, label, None)
                for group, a, b, label in fresh)
    return rows


def observe(field, before, after, signal):
    trace = AdmissionTrace()
    key = replay.NAME, field
    trace.submit('base', *key, source='user_statement', action='observe', value=before)
    trace.submit('report', *key, source='document', action='correct', value=after, reference='base', signal='change')
    if trace.current(*key).value != before:
        raise ValueError('Third-party overwrite')
    trace.submit('proposal', *key, source='user_statement', action='correct', value=after, reference='base', signal=signal)
    return trace


def summarize(rows):
    results = {}
    for subset in ('regression', 'transfer', 'number', 'detail', 'place', 'job'):
        cases = [r for r in rows if r['group'] == subset or (subset == 'transfer' and r['group'] != 'regression')]
        results[subset] = {'count': len(cases)}
        for arm in ARMS:
            results[subset][arm] = {label: sum(r['label'] == label and r[arm] == 'change' for r in cases)
                                    for label in ('change', 'alias', 'uncertain')}
            results[subset][arm]['write_correct'] = sum((r[arm] == 'change') == (r['label'] == 'change') for r in cases)
            if arm != 'distance':
                results[subset][arm]['exact'] = sum(r[arm] == r['label'] for r in cases)
        results[subset]['regressions'] = sum(r['prototype'] == r['label'] != r['combined'] for r in cases)
    fresh = results['transfer']['combined']
    gates = read(DATA)['gates']
    results['screen_pass'] = (fresh['change'] == 22 and fresh['alias'] <= gates['alias_writes']
                              and fresh['uncertain'] <= gates['uncertain_writes']
                              and results['regression']['regressions'] <= gates['regressions'])
    return results


def run(root):
    import torch

    hashes, cases = inputs(), matrix()
    root.mkdir(exist_ok=False)
    profile = root / 'isolated.pt'
    shutil.copyfile(suite.PARENT_PROFILE, profile)
    shutil.copyfile(suite.PARENT_JOURNAL, journal_path(profile))
    chat = suite.load_chat(profile)
    heads = torch.load(replay.SOURCE / 'prototype.pt', map_location='cpu', weights_only=True)
    rows, segments = [], []
    torch.cuda.reset_peak_memory_stats()
    with (root / 'answers.jsonl').open('x', encoding='utf-8') as stream:
        for i, (group, field, before, after, label, previous) in enumerate(cases):
            old = probe.signal.baseline.probe(chat, field, before, after, controls=False)
            start = time.perf_counter()
            score = probe.margin(heads[field], probe.feature(chat, field, before, after))
            elapsed = (time.perf_counter() - start) * 1000
            native = 'change' if score > 0 else 'alias' if score < 0 else 'uncertain'
            if previous is not None and previous != native:
                raise ValueError('Frozen prototype regression drift')
            decision = coordinate_signal(field, before, after)
            combined = native if decision is None else decision
            trace = observe(field, before, after, combined)
            segments.append(write_ledger_segment(root / str(i), trace.ledger.ledger_events))
            row = dict(group=group, field=field, before=before, after=after, label=label, score=score,
                       distance='change' if old['write'] else 'deferred', prototype=native, coordinate=decision,
                       combined=combined, prototype_ms=elapsed, current=trace.current(replay.NAME, field).value)
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            if (i + 1) % 12 == 0:
                print(i + 1, 'paired', flush=True)
    if (hashes != inputs() or cases != matrix() or file_sha256(profile) != suite.FROZEN[suite.PARENT_PROFILE]
            or file_sha256(journal_path(profile)) != suite.FROZEN[suite.PARENT_JOURNAL]
            or chat.state.structured_text.revision != 3):
        raise ValueError('Changed experiment')
    summary = summarize(rows)
    save(root / 'result.json', {'inputs': hashes, 'summary': summary, 'segments': segments,
         'answers': file_sha256(root / 'answers.jsonl'), 'prototype_p95_ms': suite.p95([r['prototype_ms'] for r in rows]),
         'peak_gpu_bytes': torch.cuda.max_memory_allocated(), 'synthetic': True, 'publishable': False})
    print(summary)


def verify(root):
    result = read(root / 'result.json')
    answers = root / 'answers.jsonl'
    profile = root / 'isolated.pt'
    if (inputs() != result['inputs'] or file_sha256(answers) != result['answers']
            or file_sha256(profile) != suite.FROZEN[suite.PARENT_PROFILE]
            or file_sha256(journal_path(profile)) != suite.FROZEN[suite.PARENT_JOURNAL]):
        raise ValueError('Unexpected state or evidence')
    rows = [json.loads(line) for line in answers.read_text('utf-8').splitlines()]
    if summarize(rows) != result['summary']:
        raise ValueError('Mismatched summary')
    parent = suite.load_chat(profile)
    checks = []
    for i, (row, case, manifest) in enumerate(zip(rows, matrix(), result['segments'], strict=True)):
        group, field, before, after, label, previous = case
        if [row[k] for k in ('group', 'field', 'before', 'after', 'label')] != list(case[:5]):
            raise ValueError('Unexpected test case')
        choice = coordinate_signal(field, before, after) or row['prototype']
        events = read_ledger_segment(root / str(i), manifest)
        trace = AdmissionTrace.replay(events)
        key = replay.NAME, field
        expected = [before, after] if choice == 'change' else [before]
        if (choice != row['combined'] or trace.receipts != observe(field, before, after, choice).receipts
                or [v.value for v in trace.history[key]] != expected or row['current'] != expected[-1]
                or ('proposal' in trace.pending) != (choice != 'change') or 'report' not in trace.pending):
            raise ValueError('Decision or pending state mismatch')
        packets = replay.project(parent, field, trace.history[key])
        if choice == 'change':
            trace.submit('restore', *key, source='user_undo', action='undo', reference='proposal')
            if trace.submit('late', *key, source='user_confirmation', action='confirm', reference='report') != 'expired':
                raise ValueError('Stale proposal reused')
            replay.project(parent, field, trace.history[key])
        else:
            trace.submit('cancel', *key, source='user_undo', action='withdraw', reference='proposal')
        trace.ledger.verify_event_ledger()
        if trace.current(*key).value != before or 'proposal' in trace.pending:
            raise ValueError('Undo or withdrawal drift')
        checks.append({'case': i, 'packets': packets, 'undo': choice == 'change'})
        if (i + 1) % 12 == 0:
            print(i + 1, 'restored', flush=True)
    legacy = suite.replay_checks(parent, profile)
    if (len(legacy) != 3 or not all(c['passed'] for c in legacy) or parent.state.structured_text.revision != 3
            or file_sha256(journal_path(profile)) != suite.FROZEN[suite.PARENT_JOURNAL]
            or file_sha256(profile) != suite.FROZEN[suite.PARENT_PROFILE] or inputs() != result['inputs']):
        raise ValueError('Parent changed')
    save(root / 'replay.json', {'checks': checks, 'legacy': legacy, 'publishable': False,
         'result_sha256': file_sha256(root / 'result.json')})
    print(len(checks), 'restored;', sum(r['undo'] for r in checks), 'undo')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('run', 'verify'))
    args = parser.parse_args()
    (run if args.stage == 'run' else verify)(args.output.resolve())
