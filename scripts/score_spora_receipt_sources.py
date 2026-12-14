"""Summarize project review labels; never infer semantics from answer substrings."""
import argparse
import hashlib
import json
from pathlib import Path


ARMS = ('raw', 'label', 'select', 'hypothesis')
GROUPS = {
    'missing': (0, 4, 8, 10, 12, 14),
    'counted': (1, 2, 5, 6, 9, 13),
    'lookup': (3, 7, 11, 15),
}


def pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'Changed {path.name}')
    return json.loads(raw)


def grade(rows, labels):
    if len(rows) != 16 or len(labels) != 16:
        raise ValueError('Expected all 16 questions')
    correct, grounded, truncated, unavailable = set(), set(), set(), set()
    for i, (row, label) in enumerate(zip(rows, labels, strict=True)):
        if row['ended'] is not True:
            truncated.add(i)
        if row['status'] != 'observed' or row['body'] is not True:
            unavailable.add(i)
        if i in truncated or i in unavailable:
            if label != '--':
                raise ValueError('Cannot grade incomplete or unseparated text')
            continue
        if not isinstance(label, str) or len(label) != 2 or any(bit not in '01' for bit in label):
            raise ValueError('Expected conclusion and evidence bits')
        if label[0] == '1':
            correct.add(i)
        if label[1] == '1':
            grounded.add(i)
    strict = correct & grounded
    groups = {name: sorted(strict.intersection(ids)) for name, ids in GROUPS.items()}
    complete = {str(n): [start//4 for start in range(0, 16, 4) if set(range(start, start+n)) <= strict]
                for n in (3, 4)}
    return dict(correct=sorted(correct), grounded=sorted(grounded), strict=sorted(strict),
                truncated=sorted(truncated), unavailable=sorted(unavailable), groups=groups, complete=complete)


def summarize(root, review):
    if review['source'] != 'synthetic_project_review' or set(review['labels']) != set(ARMS):
        raise ValueError('Not a full project review')
    result = pinned(root/'result.json', review['result'])
    if result['protocol']['plan'] != review['plan']:
        raise ValueError('Review refers to another input plan')
    scores = {}
    for arm in ARMS:
        rows = []
        for offset in (0, 8):
            key = f'{arm}-{offset}'
            batch = pinned(root/(key+'.json'), result['files'][key])
            summary = result['summary'][key]
            if len(summary) != 8 or [len(seq) for seq in batch['sequences']] != [r['length'] for r in summary]:
                raise ValueError('Incorrect batch shape')
            rows.extend(summary)
        scores[arm] = grade(rows, review['labels'][arm])
    for arm, baseline in (('label', 'raw'), ('select', 'label'), ('hypothesis', 'label')):
        before, after = scores[baseline], scores[arm]
        after['comparison'] = dict(baseline=baseline,
                                   gained=sorted(set(after['strict'])-set(before['strict'])),
                                   lost=sorted(set(before['strict'])-set(after['strict'])),
                                   new_truncations=sorted(set(after['truncated'])-set(before['truncated'])))
    return scores


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('review', type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.root, json.loads(args.review.read_bytes()))))
