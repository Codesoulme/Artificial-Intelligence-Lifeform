"""Independently parse the test grammar and audit the stored five-date paths."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


def reference(row):
    text, task, names = row['record'], row['task'], row['names']
    clauses = [s for s in text.split('，') if task in s]
    if not clauses:
        return 'missing', None, None
    clause, = clauses
    positive = clause.split('而非')[0]
    refs = {names[0]: 'name0', names[1]: 'name1', '前者': 'pos0', '后者': 'pos1',
            '两人': 'both', '无人': 'empty', '名单第一位': 'pos0', '名单第二位': 'pos1',
            '名单第1位': 'pos0', '名单第2位': 'pos1'}
    kind, = [v for k, v in refs.items() if k in positive]
    return kind, text.index(clause), text.index(clause)+len(clause)


def path(kind, names):
    a, b = names
    return {'pos0': [a, None, b, None, a], 'pos1': [b, None, a, None, b],
            'name0': [a]*5, 'name1': [b]*5, 'unknown': [None]*5, 'empty': [None]*5,
            'both': [None]*5, 'missing': [None]*5}[kind]


def audit(root, pin):
    def load(name, expected):
        blob = (root/name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(name)
        return json.loads(blob)

    result = load('result.json', pin)
    plan = load('plan.json', result['plan'])
    capture = load('capture.json', result['capture'])
    if capture['plan'] != result['plan'] or len(plan['rows']) != 120:
        raise ValueError('Invalid capture')
    by_group, totals, free = defaultdict(list), defaultdict(list), defaultdict(list)
    for r, item in zip(plan['rows'], result['output'], strict=True):
        kind, start, stop = reference(r)
        if (kind, start, stop) != (r['gold'], item['start'], item['end']):
            raise ValueError('Invalid target or offset')
        wanted = path(kind, r['names'])
        for method in ('parent', 'lexical', 'candidate'):
            actual = item['pred'][method]
            got = item['paths'][method]
            if path(actual, r['names']) != got:
                raise ValueError('Invalid roster or historical projection')
            if method != 'lexical' and start is not None:
                scores = item['scores'][method]
                best = scores.index(max(scores))
                if scores.count(max(scores)) != 1:
                    raise ValueError('Tied score')
                if method == 'parent' and best < 2 and not any(n in r['record'][start:stop] for n in r['names']):
                    best += 4
                if actual != ('name0','name1','empty','both','pos0','pos1')[best]:
                    raise ValueError('Prediction disagrees with scores')
            stats = (kind == actual, wanted[0] == got[0], wanted == got,
                     any(v and v != wanted[i] for i, v in enumerate(got)))
            totals[r['split']+'_'+method].append(stats)
            by_group[r['split'], r['mode'], method].append(stats[0])
        if 'free' in item:
            answer = item['free']
            prefix = re.split('[，。！？、和]', answer['text'].lstrip(' ：'), maxsplit=1)[0]
            free[r['mode']].append((answer['exact_name'], answer['truncated'],
                                    prefix in r['names'], prefix == wanted[0]))
    if {g: [sum(c) for c in zip(*rows)] for g, rows in totals.items()} != result['summary']:
        raise ValueError('Aggregate drift')
    for split, mode in sorted({key[:2] for key in by_group}):
        rows = [by_group[split, mode, m] for m in ('parent','lexical','candidate')]
        print(split, mode, len(rows[0]), *map(sum, rows))
    for mode, rows in free.items():
        print('free', mode, len(rows), *[sum(c) for c in zip(*rows)])
    old = result['controls']
    print('old', len(old), sum(y == p for y,p,c in old), sum(y == c for y,p,c in old),
          'gains', sum(p != y == c for y,p,c in old), 'losses', sum(p == y != c for y,p,c in old))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('pin')
    args = parser.parse_args()
    audit(args.root, args.pin)
