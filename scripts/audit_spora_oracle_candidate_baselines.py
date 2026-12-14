"""Deterministic event-set baselines under gold argument candidates.

Read train_base only; group by source text and apply a fixed hash partition.
Outputs are isolated research artifacts, not a memory writer.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path
import json

from scripts.train_spora_event_set import ROOT, SOURCE, collect, digest, finish_metrics


def measure(gold, predicted):
    # DP over gold masks rather than candidate masks: source permits at most 4 gold events.
    states = {0: 0}
    for candidate in predicted:
        updated = dict(states)
        for mask, score in states.items():
            for i, event in enumerate(gold):
                if not mask & (1 << i):
                    new_mask = mask | (1 << i)
                    updated[new_mask] = max(updated.get(new_mask, 0),
                                            score + len(set(event) & set(candidate)))
        states = updated
    return {'groups': 1, 'gold_events': len(gold), 'predicted_events': len(predicted),
            'exact_events': sum((Counter(gold) & Counter(predicted)).values()),
            'gold_arguments': sum(map(len, gold)), 'predicted_arguments': sum(map(len, predicted)),
            'matched_arguments': max(states.values()), 'exact_sets': int(Counter(gold) == Counter(predicted)),
            'correct_event_count': int(len(gold) == len(predicted)), 'empty_output_groups': int(not predicted)}


def baseline(nodes, mode):
    by_role = defaultdict(list)
    for node in nodes:
        by_role[node[0]].append(node)
    roles = sorted(by_role)
    if mode == 'singletons':
        return [(node,) for node in nodes]
    if mode == 'one_if_unique':
        return [tuple(nodes)] if all(len(by_role[role]) == 1 for role in roles) else []
    if mode == 'cartesian':
        return [tuple(sorted(event)) for event in product(*(by_role[r] for r in roles))]
    raise ValueError(mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--max-candidates', type=int, default=256)
    args = parser.parse_args()
    output = args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs) or output.exists() or args.max_candidates < 1:
        parser.error('output must be a new directory inside runs; cap must be positive')
    inputs = [SOURCE, Path(__file__), ROOT / 'scripts/train_spora_event_set.py',
              ROOT / 'spora/research_event_set.py']
    hashes = {str(path.resolve()): digest(path) for path in inputs}
    groups, exclusions, counts = collect(160, 4)
    totals = defaultdict(Counter)
    details = []
    for group in groups:
        gold = [tuple(sorted(event)) for event in group['events']]
        nodes = sorted({node for event in gold for node in event})
        partition = 'development' if int(sha256(group['text'].encode('utf-8')).hexdigest()[:8], 16) % 5 == 0 else 'train'
        if not nodes or any(not event for event in gold):
            details.append({'info': group['info'], 'partition': partition, 'excluded': 'empty_gold_event'})
            continue
        role_counts = Counter(node[0] for node in nodes)
        candidate_count = prod(role_counts.values())
        if candidate_count > args.max_candidates:
            details.append({'info': group['info'], 'partition': partition, 'excluded': 'candidate_cap',
                            'cartesian_candidate_count': candidate_count})
            continue
        row = {'info': group['info'], 'partition': partition, 'nodes': [list(node) for node in nodes],
               'cartesian_candidate_count': candidate_count, 'predictions': {}}
        for mode in ('singletons', 'one_if_unique', 'cartesian'):
            predicted = baseline(nodes, mode)
            result = measure(gold, predicted)
            totals[(partition, mode, 'all')].update(result)
            if len(gold) > 1:
                totals[(partition, mode, 'multiple_events')].update(result)
            row['predictions'][mode] = [[list(node) for node in event] for event in predicted]
        details.append(row)
    if any(digest(Path(path)) != value for path, value in hashes.items()):
        raise RuntimeError('An input changed during evaluation')
    scores = {f'{p}/{m}/{s}': finish_metrics(c) for (p, m, s), c in totals.items()}
    output.mkdir(parents=True, exist_ok=False)
    report = {'input_sha256': hashes, 'source_counts': dict(counts),
              'settings': {'max_chars': 160, 'max_events': 4, 'max_cartesian_candidates': args.max_candidates,
                           'split': 'sha256(text) first 8 hex modulo 5, zero is development'},
              'metrics': scores, 'source_exclusions': exclusions, 'groups': details,
              'limitations': ['Gold roles, spans, type and trigger supplied; no candidate extraction is measured',
                              'Baselines use no text features and cannot reject spurious candidates',
                              'Cartesian candidates assume every event has one argument from every observed role',
                              'Role multiplicity per event excluded by input collector; exact duplicate events collapse',
                              'Gold annotations may be incomplete; no personal memory is modified',
                              'A hash split from train_base, not an untouched official test set']}
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(output), 'metrics': scores,
                      'excluded': dict(Counter(x.get('excluded') for x in details if 'excluded' in x))}, ensure_ascii=False))


if __name__ == '__main__':
    main()
