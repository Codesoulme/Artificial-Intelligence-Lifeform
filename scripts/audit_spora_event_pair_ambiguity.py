"""Audit whether gold argument co-occurrence determines an event set.

Run from the repository root with ``python -m scripts.audit_spora_event_pair_ambiguity
runs/<new-directory>``. Only the training source used by collect is read.
"""

import argparse
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path
import json

from scripts.train_spora_event_set import ROOT, SOURCE, collect, digest


SLOTS = 4
MAX_CHARS = 160


def candidate_events(nodes, edges, limit):
    """Enumerate nonempty role-unique cliques."""
    candidates = []

    def extend(prefix, choices, roles):
        for position, index in enumerate(choices):
            role = nodes[index][0]
            if role in roles:
                continue
            event = prefix + (index,)
            candidates.append(event)
            if len(candidates) > limit:
                return False
            remaining = [other for other in choices[position + 1:]
                         if (index, other) in edges]
            if not extend(event, remaining, roles | {role}):
                return False
        return True

    if not extend((), list(range(len(nodes))), set()):
        return None
    return candidates


def audit_group(group, candidate_limit, subset_limit):
    gold = {tuple(event) for event in group['events']}
    nodes = sorted({argument for event in gold for argument in event})
    indices = {argument: index for index, argument in enumerate(nodes)}
    gold_indices = frozenset(tuple(sorted(indices[a] for a in event)) for event in gold)
    if any(not event for event in gold_indices):
        return {'info': group['info'], 'status': 'indeterminate',
                'reason': 'empty_gold_event'}
    edges = {tuple(sorted((indices[a], indices[b])))
             for event in gold for a, b in combinations(event, 2)}
    edge_list = sorted(edges)
    edge_index = {edge: i for i, edge in enumerate(edge_list)}
    target_nodes = (1 << len(nodes)) - 1
    target_edges = (1 << len(edge_list)) - 1
    result = {'info': group['info'], 'nodes': [list(node) for node in nodes],
              'edges': [list(edge) for edge in edge_list],
              'gold_events': [list(event) for event in sorted(gold_indices)]}
    candidates = candidate_events(nodes, edges, candidate_limit)
    if candidates is None:
        return result | {'status': 'indeterminate', 'reason': 'candidate_event_limit',
                         'candidate_event_count_lower_bound': candidate_limit + 1}
    space = sum(comb(len(candidates), k) for k in range(min(SLOTS, len(candidates)) + 1))
    fixed_size = len(gold_indices)
    fixed_space = comb(len(candidates), fixed_size) if fixed_size <= len(candidates) else 0
    result.update(candidate_event_count=len(candidates), candidate_subset_count=space,
                  fixed_count_subset_count=fixed_space)
    run_unknown = space <= subset_limit
    run_fixed = fixed_space <= subset_limit
    if not run_unknown and not run_fixed:
        return result | {'status': 'indeterminate', 'fixed_count_status': 'indeterminate',
                         'reason': 'candidate_subset_limit'}

    masks = []
    for event in candidates:
        node_mask = sum(1 << i for i in event)
        edge_mask = sum(1 << edge_index[pair] for pair in combinations(event, 2))
        masks.append((node_mask, edge_mask))
    matches = Counter()
    witnesses = {}
    sizes = range(min(SLOTS, len(candidates)) + 1) if run_unknown else [fixed_size]
    for size in sizes:
        for selection in combinations(range(len(candidates)), size):
            node_mask = edge_mask = 0
            for index in selection:
                node_mask |= masks[index][0]
                edge_mask |= masks[index][1]
            if node_mask == target_nodes and edge_mask == target_edges:
                matches[size] += 1
                event_set = frozenset(candidates[index] for index in selection)
                if event_set != gold_indices and size not in witnesses:
                    witnesses[size] = [list(event) for event in sorted(event_set)]
    if not matches:
        raise RuntimeError('Gold event set was not found in its candidate space')
    fixed_witness = witnesses.get(len(gold_indices))
    witness = next(iter(witnesses.values()), None)
    return result | {'status': ('ambiguous' if witness is not None else 'unique_within_model') if run_unknown else 'indeterminate',
                     'fixed_count_status': 'ambiguous' if fixed_witness is not None else 'unique_within_model',
                     'reason': None if run_unknown else 'candidate_subset_limit',
                     'gold_event_count': len(gold_indices),
                     'matching_event_set_count': sum(matches.values()),
                     'matching_event_set_counts_by_size': dict(matches),
                     'alternative_events': witness, 'fixed_count_alternative_events': fixed_witness,
                     'candidate_subsets_examined': space if run_unknown else fixed_space}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new directory under runs')
    parser.add_argument('--max-candidates', type=int, default=1000,
                        help='maximum candidate events per group (default: 1000)')
    parser.add_argument('--max-subsets', type=int, default=100000,
                        help='maximum candidate event sets per group (default: 100000)')
    args = parser.parse_args()
    if args.max_candidates < 1 or args.max_subsets < 1:
        parser.error('limits must be positive')
    output = args.output.resolve()
    runs = (ROOT / 'runs').resolve()
    if output == runs or not output.is_relative_to(runs):
        parser.error('output must be a new directory inside runs')
    if output.exists():
        parser.error('output directory already exists')

    paths = [SOURCE, Path(__file__), ROOT / 'scripts/train_spora_event_set.py']
    provenance = {str(path.resolve()): digest(path) for path in paths}
    groups, exclusions, counts = collect(MAX_CHARS, SLOTS)
    details = [audit_group(group, args.max_candidates, args.max_subsets) for group in groups]
    if any(digest(Path(path)) != value for path, value in provenance.items()):
        raise RuntimeError('An input changed during the audit')
    summary = dict(Counter(item['status'] for item in details))
    fixed_summary = dict(Counter(item.get('fixed_count_status', 'indeterminate') for item in details))
    report = {
        'input_sha256': provenance,
        'settings': {'max_chars': MAX_CHARS, 'slots': SLOTS,
                     'max_candidates': args.max_candidates, 'max_subsets': args.max_subsets},
        'source_counts': dict(counts), 'excluded': exclusions,
        'status_counts': summary, 'fixed_count_status_counts': fixed_summary, 'groups': details,
        'interpretation': {
            'node': '[role, start, end], with half-open character offsets',
            'edges': 'undirected node-index pairs co-occurring in a gold event',
            'candidate': 'any nonempty subset of observed nodes forming a clique with at most one node per role; includes singleton events',
            'candidate_event_set': 'a set of distinct candidates of size zero through four; fixed_count_status restricts the size to the gold event count',
            'unique_within_model': 'exactly one candidate event set has the observed nodes and edges; only under the stated restrictions',
            'ambiguous': 'the gold set and the reported alternative give identical nodes and edges',
            'indeterminate': 'a candidate enumeration or subset budget was exceeded; no uniqueness conclusion',
        },
        'limitations': [
            'Gold nodes, event type and trigger are given; absent nodes and events outside the observed graph cannot be recovered.',
            'The four-event limit and one argument per role are assumptions inherited from collection; event multiplicity is not represented.',
            'Empty events are excluded; no semantic or event-type validity filter is applied.',
            'Only retained groups from train_base are considered; exclusions and training-source bias limit conclusions.',
            'No ambiguity found is a uniqueness result only within the fully enumerated candidate model, not proof for unrestricted events.',
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'output': str(output), 'status_counts': summary, 'fixed_count_status_counts': fixed_summary,
                      'source_counts': dict(counts)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
