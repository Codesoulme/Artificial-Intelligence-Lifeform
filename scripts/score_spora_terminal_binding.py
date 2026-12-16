"""Audit paired score shifts and readout offsets without fitting another classifier."""
from argparse import ArgumentParser
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import mean, median

from scripts.score_spora_receipt_sources import pinned


RESULT = 'd48bd17efe10ebd6d67d9529d1e04f9031cb6a21f68034c351e839c8ffee95f8'
PLAN = 'ebadae4e03e99f0b86ff977b3b836cf65df93eee2ad6d340bae01d8d579f3c96'
RECEIPT = re.compile(r'([^。]+)改期结果：(成功|拒绝)。')


def rebuild(rows):
    groups = defaultdict(dict)
    for i, row in enumerate(rows):
        history, question = row['question'].split('\n')
        target = re.fullmatch(r'根据记录，(.+)现在几点开始？', question).group(1)
        names = re.findall(r'([^。]+)原定\d\d:\d\d开始。', history)
        receipts = RECEIPT.findall(history)
        if len(set(names)) != 2 or len(receipts) != 2 or set(names) != set(dict(receipts)):
            raise ValueError('Invalid course pair')
        first, second = [name for name, _ in receipts]
        values = {name: int(status == '成功') for name, status in receipts}
        other = next(name for name in names if name != target)
        bits = values[target], values[other]
        key = (tuple(names), first, target)
        if (row['split'] != 'test' or bits in groups[key] or (row['own'], row['other']) != bits
                or (row['earliest'], row['latest']) != (values[first], values[second])
                or row['target'] != names.index(target) or row['first'] != names.index(first)):
            raise ValueError('Mismatched trial labels')
        groups[key][bits] = i
    if len(groups) != 16 or any(len(block) != 4 for block in groups.values()):
        raise ValueError('Missing receipt combination')
    return groups


def contrast(groups, scores):
    if len(scores) != 64 or not all(map(math.isfinite, scores)):
        raise ValueError('Expected 64 finite scores')
    own, other, gaps, offsets, within = [], [], [], [], []
    for block in groups.values():
        a, b, c, d = [scores[block[x, y]] for x in (0, 1) for y in (0, 1)]
        own.extend((c-a, d-b))
        other.extend((b-a, d-c))
        gaps.append(c-b)
        offset = mean((a, b, c, d))
        offsets.append(offset)
        within.extend((v-offset)**2 for v in (a, b, c, d))
    total = sum((v-mean(offsets))**2 for v in scores)
    return dict(own_positive=sum(v > 0 for v in own), other_positive=sum(v > 0 for v in other),
                own_median=median(own), other_median=median(other),
                own_larger=sum(abs(x) > abs(y) for x, y in zip(own, other, strict=True)),
                target_over_other=sum(v > 0 for v in gaps), ties=sum(v == 0 for v in gaps),
                between_fraction=1-sum(within)/total if total else None)


def audit(root):
    report = pinned(root/'result.json', RESULT)
    if report['protocol']['plan'] != PLAN:
        raise ValueError('Unexpected plan')
    rows = pinned(root/'plan.json', PLAN)['rows'][64:]
    groups = rebuild(rows)
    output = {}
    for task in ('own', 'other'):
        record = report['results'][task+'_probe']
        scores = record['scores']
        correct = [(v > 0) == row[task] and v != 0 for row, v in zip(rows, scores, strict=True)]
        by_history = defaultdict(list)
        for row, hit in zip(rows, correct, strict=True):
            if row['own'] != row['other']:
                by_history[row['question'].split('\n')[0]].append(hit)
        if (len(by_history) != 16 or any(len(items) != 2 for items in by_history.values())
                or sum(correct) != record['correct']
                or sum(map(all, by_history.values())) != record['switch_target']):
            raise ValueError('Score mismatch')
        output[task] = contrast(groups, scores)
    return output


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
