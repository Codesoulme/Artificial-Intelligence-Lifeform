"""Two consecutive judgments per person, without teacher forcing, then dated replay."""

import argparse
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import audit_spora_prompt_factors as factors
from scripts.run_spora_revision_pairs import read, save, file_sha256
from spora import research_dated_admission as dated
from spora.language_training import atomic_save
from spora.research_revision_ledger import verify_ledger_segments, write_ledger_segment
from spora.research_scoped_alias import ScopedAliasTrace
import torch


source, audit = factors.source, factors.audit
DEV = ROOT / 'runs/research/spora-prompt-factors-v1-20261214'
PIN = '3e378cae1822abe78c92cfa031bc146afe7e43492198e8bcd4cbf3802639b6fe'
DATA = ROOT / 'data/spora-dated-transfer-v1.json'
ARMS = ('parent', 'original', 'named', 'centered', 'precedent', 'values', 'agreement')
PAIRS = ((0, 1), (0, 2), (1, 2))
STYLES = ('000', '111', 'values')


def setup():
    if file_sha256(DEV / 'result.json') != PIN:
        raise ValueError('Changed development result')
    result = read(DEV / 'result.json')
    inputs, rows, names, heads, packet = source.bound()
    if (file_sha256(DEV / 'anchor-model.pt') != result['model'] or file_sha256(DEV / 'features.json') != result['features']
            or read(DEV / 'features.json')['inputs'] != inputs or file_sha256(factors.__file__) != result['script']
            or file_sha256(factors.alignment.__file__) != result['module']):
        raise ValueError('Calibration changed')
    old, earlier = audit.scope.partitions()
    used = {v for cases in (old | earlier | rows).values() for _, a, b, _ in cases for v in (a, b)}
    used.update(v for _, _, a, b, _ in source.probe.signal.cases() for v in (a, b))
    people = {n for group in names.values() for n in group}
    data = read(DATA)
    if data['scope'] != 'synthetic_only':
        raise ValueError('Expected isolated histories')
    episodes = data['episodes']
    counts = Counter()
    for name, field, values, sequence in episodes:
        if (name in people or len(values) != 3 or len(set(values)) != 3 or used.intersection(values)
                or not all(isinstance(x, str) and x.strip() for x in (name, *values))):
            raise ValueError(f'Invalid or repeated episode: {name}, {used.intersection(values)}')
        counts[field, sequence] += 1
        used.update(values)
        people.add(name)
    if counts != {(f, order): 4 for f in audit.learn.FIELDS for order in ('AAB', 'ABB')}:
        raise ValueError('Unbalanced histories')
    binding = dict(parent=PIN, data=file_sha256(DATA), script=file_sha256(__file__),
                   calendar=file_sha256(dated.__file__), timeline=file_sha256(ROOT / 'spora/research_version_timeline.py'),
                   dates=file_sha256(ROOT / 'spora/calendar_history.py'))
    return binding, episodes, heads, packet, audit.load(DEV / 'anchor-model.pt')


def decisions(rows, matrices, model, heads, packet):
    original = factors.evaluate(rows, matrices['000'], '000', model, heads, packet)
    named = factors.evaluate(rows, matrices['111'], '111', model, heads, packet)
    only = audit.scope.predict(rows, matrices['values'], model['refit']['values'], {})
    result = {k: factors.decisions(group) for k, group in [
        ('parent', original['parent']), ('original', original['local']), ('named', named['local']),
        ('centered', named['center_local']), ('precedent', original['precedent']), ('values', only)]}
    result['agreement'] = [a if a == b else 'uncertain' for a, b in zip(result['original'], result['centered'], strict=True)]
    return result


def comparisons(episodes):
    # Only one real branch is consumed. Precompute both possibilities without exposing a sibling or a label.
    return [(field, values[i], values[j], None) for _, field, values, _ in episodes for i, j in PAIRS]


def calendar_row(trace, effective, observed):
    event = trace.ledger.ledger_events[-1]
    return dict(event=event['event_id'], hash=event['event_hash'], effective=effective, observed=observed)


def simulate(episodes, predictions, calendar):
    trace = ScopedAliasTrace()
    dates, selected = [], []
    for step, (effective, observed) in enumerate(calendar):
        for i, (name, field, values, _) in enumerate(episodes):
            current = trace.current(name, field)
            signal = None
            if step:
                before = values.index(current.value)
                index = i * len(PAIRS) + PAIRS.index((before, step))
                signal = predictions[index]
                selected.append((i, before, step, signal))
            trace.submit(f'{i}:{step}', name, field, value=values[step], source='user_statement', signal=signal,
                         action='correct' if step else 'observe', reference=current.event if current else None)
            dates.append(calendar_row(trace, effective, observed))
    return trace, dates, selected


def encode(root, inputs, episodes, heads, packet, model):
    root.mkdir(exist_ok=False)
    profile, chat = source.isolate(root)
    rows = comparisons(episodes)
    hashes, matrices = {}, {}
    torch.cuda.reset_peak_memory_stats()
    for style in STYLES:
        x = torch.stack([source.feature(chat, style, episodes[i // 3][0], field, a, b)
                         for i, (field, a, b, _) in enumerate(rows)])
        matrices[style] = source.validate(x, len(rows))
        path = root / (style + '.pt')
        atomic_save(x, path)
        hashes[style] = file_sha256(path)
        print(style, len(x), 'comparisons', flush=True)
    source.check_isolation(profile, chat)
    calendar = read(DATA)['dates']
    streams = {}
    for arm, predictions in decisions(rows, matrices, model, heads, packet).items():
        trace, dates, _ = simulate(episodes, predictions, calendar)
        segment = write_ledger_segment(root / arm, trace.ledger.ledger_events)
        streams[arm] = dict(segment=segment, dates=dates)
    if file_sha256(DATA) != inputs['data'] or file_sha256(__file__) != inputs['script']:
        raise ValueError('Changed experiment during acquisition')
    save(root / 'manifest.json', dict(inputs=inputs, hashes=hashes, streams=streams,
         peak_gpu_bytes=torch.cuda.max_memory_allocated(), synthetic=True, publishable=False))


def grade(trace, dates, selected, episodes, calendar):
    projection = dated.DatedAdmissions(trace, dates)
    timing = [(date.fromisoformat(a), date.fromisoformat(b)) for a, b in calendar]
    if len(timing) != 3 or not timing[0][0] <= timing[0][1] < timing[1][0] < timing[1][1] < timing[2][0] < timing[2][1]:
        raise ValueError('Expected two delayed notices')
    today = timing[-1][1]
    counts = Counter()
    details = []
    for i, (name, field, values, sequence) in enumerate(episodes):
        trajectory = []
        for step, (effective, known) in enumerate(timing):
            for cutoff in sorted({known - timedelta(days=1), known, today}):
                day = effective
                observed_step = step - int(cutoff < known)
                expected = None if observed_step < 0 else values[sequence.index(sequence[observed_step])]
                actual = projection.read(name, field, as_of=day, known_by=cutoff, today=today)
                trajectory.append(dict(day=str(day), known=str(cutoff), actual=actual.value if actual else None,
                                       expected=expected))
        events = [v.value for v in trace.history[name, field]]
        right = all(p['actual'] == p['expected'] for p in trajectory)
        exact = events == [values[0], values[sequence.index('B')]]
        counts['history_correct'] += int(right and exact)
        counts['final_exact'] += int(events[-1] == values[sequence.index('B')])
        counts['final_equivalent'] += int(sequence[values.index(events[-1])] == 'B')
        counts['order_' + sequence] += int(right and exact)
        details.append(dict(name=name, trajectory=trajectory, history=events, correct=right and exact))
    for i, before, step, signal in selected:
        labels = episodes[i][-1]
        changed = labels[before] != labels[step]
        counts['false_write'] += int(not changed and signal == 'change')
        counts['missed'] += int(changed and signal != 'change')
        counts['uncertain'] += int(signal == 'uncertain')
        counts['pending'] += int(signal != 'change')
        counts['needed_changes'] += int(changed)
        counts['off_path'] += int(step == 2 and before != labels.index(labels[1]))
    if len(selected) != 2 * len(episodes) or counts['pending'] != len(trace.pending) or trace.aliases:
        raise ValueError('Missing observation or inferred evidence')
    return counts, details


def verify(root, inputs, episodes, heads, packet, model):
    manifest = read(root / 'manifest.json')
    if inputs != manifest['inputs']:
        raise ValueError('Experiment changed')
    calendar = read(DATA)['dates']
    rows = comparisons(episodes)
    matrices = {}
    for style in STYLES:
        path = root / (style + '.pt')
        if file_sha256(path) != manifest['hashes'][style]:
            raise ValueError('Changed hidden states')
        matrices[style] = source.validate(audit.load(path), len(rows))
    scores, details = {}, {}
    for arm, predictions in decisions(rows, matrices, model, heads, packet).items():
        stream = manifest['streams'][arm]
        log = verify_ledger_segments([stream['segment']], root / arm)
        trace = ScopedAliasTrace.replay(log['events'])
        reference, dates, selected = simulate(episodes, predictions, calendar)
        if (trace.receipts != reference.receipts or trace.history != reference.history or trace.pending != reference.pending
                or [(d['effective'], d['observed']) for d in dates] != [(d['effective'], d['observed']) for d in stream['dates']]):
            raise ValueError('Changed stream or calendar')
        scores[arm], details[arm] = grade(trace, stream['dates'], selected, episodes, calendar)
        print(arm, dict(scores[arm]))
    chosen = scores['agreement']
    passed = (chosen['history_correct'] == len(episodes) and chosen['false_write'] == chosen['missed'] == 0
              and chosen['history_correct'] > max(scores[k]['history_correct'] for k in ('parent', 'precedent')))
    save(root / 'histories.json', details)
    save(root / 'result.json', dict(scores=scores, manifest=file_sha256(root / 'manifest.json'),
         histories=file_sha256(root / 'histories.json'), screen_pass=passed, synthetic=True, publishable=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('stage', choices=('encode', 'verify'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    (encode if args.stage == 'encode' else verify)(args.output.resolve(), *setup())
