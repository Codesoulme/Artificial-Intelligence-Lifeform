"""Independent, tensor-free checks on saved role decisions and paired counts."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'runs/research/spora-role-subspace-v1-20261215/result.json'
HISTORY = ('old', 'first', 'second', 'agency住处', 'agency职务', 'position住处', 'position职务',
           '住处', '职务', '籍贯', '年龄')


def checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Unexpected input: '+str(path))
    return json.loads(raw)


def recount(pred):
    if len(pred) != 192 or not all(x in (0, 1, 2) for x in pred):
        raise ValueError('Invalid predictions')
    counts = dict(correct=0, square=0, requested=0, rebound=0, invented=0, missed=0)
    frames = [0] * 4
    for i in range(0, len(pred), 6):
        a, b, c, d, e, f = pred[i:i+6]
        counts['correct'] += sum(x == y for x, y in zip((a, b, c, d, e, f), (0, 1, 2, 1, 0, 2)))
        square = (a, b, d, e) == (0, 1, 1, 0)
        counts['square'] += square
        frames[i//48] += square
        counts['requested'] += int((a, b) == (0, 1)) + int((d, e) == (1, 0))
        counts['rebound'] += int((a, d) == (0, 1)) + int((b, e) == (1, 0))
        counts['invented'] += int(c != 2) + int(f != 2)
        counts['missed'] += (a, b, d, e).count(2)
    for metric, step in [('topic_flips', 24), ('length_flips', 12), ('name_flips', 6)]:
        counts[metric] = sum(x != pred[i+step] for i, x in enumerate(pred) if i//step % 2 == 0)
    return counts, frames


def seen_order(steps):
    # Historical support was sorted by frame, whereas the probe uses addition order.
    frames = []
    for i in range(1, 13):
        current = set(steps[i]['units'])
        if steps[i]['name'] != f'add{i}' or not set(frames) < current or len(current) != i:
            raise ValueError('Invalid historical additions')
        frame, = current.difference(frames)
        frames.append(frame)
    return sorted(range(12), key=frames.__getitem__)


def audit(result, old, order):
    report = result['report']
    for group, keys in [('history', HISTORY), ('anchors', ['anchors']), ('seen', ['seen'])]:
        baseline = [p for key in keys for p in old[key]['parent']]
        pred = report[group]['parent']['pred']
        if group == 'seen':
            if len(pred) != 12 or order != old['seen']['local']['selected']:
                raise ValueError('Unexpected historical support order')
            pred = [pred[i] for i in order]
        if baseline != pred:
            raise ValueError('Changed historical decisions: '+group)
    for name in ('one', 'two'):
        for arm, row in report[name].items():
            counts, frames = recount(row['pred'])
            if any(row['metric'][k] != v for k, v in counts.items()):
                raise ValueError('Paired count mismatch')
            print(name, arm, 'squares by frame', frames)
    for arm, row in report['history'].items():
        offset = lost = gained = 0
        for key in HISTORY:
            labels = old[key]['labels']
            items = list(zip(labels, old[key]['parent'], row['pred'][offset:offset+len(labels)], strict=True))
            lost += sum(p == y != v for y, p, v in items)
            gained += sum(p != y == v for y, p, v in items)
            offset += len(labels)
        if offset != len(row['pred']) or (lost, gained) != (row['metric']['lost'], row['metric']['gained']):
            raise ValueError('Changed regression accounting')
        print(arm, offset, 'lost', lost, 'gained', gained)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('sha256')
    args = parser.parse_args()
    result = checked(args.report, args.sha256)
    previous = checked(SOURCE, '95c2783c8607b71a5006ea522e99b4be11c11eddd1ba80d4eeb1e3e8b2f66b3d')
    additions = checked(SOURCE.parents[1]/'spora-independent-roles-v1-20261215/result.json',
                        'b6bce91555af80e53615b341df481c46cbbba1c0b5091015d9a5389186172be3')
    audit(result, previous['steps'][12]['results'], seen_order(additions['steps']))
