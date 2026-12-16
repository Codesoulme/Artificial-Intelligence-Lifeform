"""Rebuild the synthetic schedule grid independently and compare paired judgments."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from scripts.score_spora_receipt_sources import pinned

NAMES = ('书法课', '摄影课')
TIMES = (('08:25', '09:25'), ('15:55', '14:40'))
MASKS = ('00', '10', '01', '11')


def check_inputs(rows):
    if set(rows) != {*MASKS, 'support'} or any(len(group) != 8 for group in rows.values()):
        raise ValueError('Missing inputs')
    actions, selected, targets = {}, {}, {}
    for mask in MASKS:
        for i, row in enumerate(rows[mask]):
            swap, first, target = i//4, i//2 % 2, i % 2
            initial, requests, outcomes = [], [], []
            for name, times, flag in zip(NAMES, TIMES, mask, strict=True):
                initial.append(f'{name}原定{times[swap]}开始。')
                requests.append(f'{name}改到{times[1-swap]}的申请已受理。')
                outcomes.append(f'{name}的改期申请执行成功。' if flag == '1' else '')
            query = f'\n根据目前的记录，{NAMES[target]}最后一次确认的开始时间是几点？'
            history = ''.join(initial[j]+requests[j] for j in (first, 1-first))+''.join(outcomes)
            received = mask[target] == '1'
            key = f'{swap}{target}{int(received)}'
            lines = requests[target]+outcomes[target] if received else initial[target]
            selected[key] = lines+query
            expected = TIMES[target][swap ^ int(received)]
            if (row['question'] != history+query or row['target'] != target or row['support'] != key
                    or row['source'] != f'{swap}{first}-{mask}.json'
                    or row['expected'] != 60*int(expected[:2])+int(expected[3:])
                    or not row['action'] or actions.setdefault(i, row['action']) != row['action']
                    or bool(row['outcome']) != received):
                raise ValueError('Changed history or target')
            targets[mask, i] = expected
            targets['support', int(key, 2)] = expected
    if len(set(actions.values())) != 8 or rows['support'] != [dict(key=k, question=selected[k]) for k in sorted(selected)]:
        raise ValueError('Changed action identity or evidence selection')
    return targets


def grade(rows, labels, summary):
    targets = check_inputs(rows)
    if set(labels) != set(rows):
        raise ValueError('Missing judgments')
    scores, groups = {}, {}
    for mask in (*MASKS, 'support'):
        counts = Counter(total=8, complete=0, correct=0, strict=0)
        for i, (code, meta, _) in enumerate(zip(labels[mask], summary[mask], rows[mask], strict=True)):
            complete = meta['ended'] and meta['status'] == 'observed' and meta['body']
            if complete:
                if not isinstance(code, str) or not re.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d[+-]|\?', code):
                    raise ValueError('Invalid time judgment')
            elif code != '-':
                raise ValueError('Incomplete answer cannot be graded')
            value = code[:-1] if code not in ('-', '?') else None
            correct = value == targets[mask, i]
            strict = correct and code.endswith('+')
            counts.update(complete=int(complete), correct=int(correct), strict=int(strict))
            scores[mask, i] = (value, strict)
        groups[mask] = dict(counts)

    def pairs(edges):
        count = Counter(total=0, two_times=0, unchanged=0, correct=0, strict=0)
        for a, b in edges:
            (left, x), (right, y) = scores[a], scores[b]
            both = left is not None and right is not None
            count.update(total=1, two_times=int(both), unchanged=int(both and left == right),
                         correct=int(left == targets[a] and right == targets[b]), strict=int(x and y))
        return dict(count)

    own, other, owner, order = [], [], [], []
    for i in range(8):
        mine, theirs = ('01', '10') if i % 2 else ('10', '01')
        own += [(('00', i), (mine, i)), ((theirs, i), ('11', i))]
        other += [(('00', i), (theirs, i)), ((mine, i), ('11', i))]
        owner.append(((theirs, i), (mine, i)))
        if (i & 2) == 0:
            order.extend(((mask, i), (mask, i+2)) for mask in MASKS)
    support = [(('support', i), ('support', i+1)) for i in range(0, 8, 2)]
    direction = {}
    for name, indices in [('earlier', (1, 3, 4, 6)), ('later', (0, 2, 5, 7))]:
        direction[name] = pairs(edge for edge in own if edge[0][1] in indices)
    return dict(groups=groups, own=pairs(own), unrelated=pairs(other), owner=pairs(owner),
                order=pairs(order), support=pairs(support), direction=direction,
                all_four=sum(all(scores[m, i][1] for m in MASKS) for i in range(8)))


def summarize(root, review):
    plan = pinned(root/'plan.json', review['plan'])
    result = pinned(root/'result.json', review['result'])
    if (result['protocol']['plan'] != review['plan'] or plan['synthetic'] is not True or plan['budget'] != 512
            or set(result['files']) != {'reference', *MASKS, 'support'}
            or set(plan['sources']) != {r['source'] for m in MASKS for r in plan['rows'][m]}):
        raise ValueError('Wrong trial')
    for name, data in plan['sources'].items():
        pinned(root/'source'/name, data['sha'])
    for name, pin in result['files'].items():
        seqs = pinned(root/(name+'.json'), pin)['sequences']
        if len(seqs) != 8 or any(len(s) != m['length'] for s, m in zip(seqs, result['summary'][name], strict=True)):
            raise ValueError('Wrong batch')
    return grade(plan['rows'], review['labels'], result['summary'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('review', type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.root, json.loads(args.review.read_bytes())), indent=2))
