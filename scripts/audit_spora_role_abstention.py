"""Reconstruct held-out margins before testing any new attribution method."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_spora_role_layers as layers
from spora.event_ledger import digest

PIN = '2d9492e5906677e4ca69b6a967bd9571d93e803bd953172a2b4c39e077449433'
SOURCE = ROOT/'runs/research/spora-role-layers-v1-20261215'
torch, read, sha = layers.torch, layers.read, layers.sha


def restore():
    if sha(SOURCE/'result.json') != PIN:
        raise ValueError('Unrecognized layer study')
    result = read(SOURCE/'result.json')
    if sha(SOURCE/'manifest.json') != result['manifest']:
        raise ValueError('Changed feature manifest')
    manifest = read(SOURCE/'manifest.json')
    if manifest['plan'] != layers.plan() or sha(SOURCE/'features.pt') != manifest['bank']:
        raise ValueError('Changed experiment')
    groups, _, parent = layers.inputs()
    features = torch.load(SOURCE/'features.pt', map_location='cpu', weights_only=True)
    texts = dict.fromkeys(s for rows in groups.values() for s, _ in rows)
    bank = dict(zip(texts, features, strict=True))
    x, y = batch(bank, groups['anchors'] + groups['train'])
    weights = layers.study.fit(x, y)
    if digest(weights.numpy().tobytes()) != result['weights']:
        raise ValueError('Fit drift')
    return groups, bank, parent, weights, result


def batch(bank, rows):
    return torch.stack([bank[s] for s, _ in rows]), [y for _, y in rows]


def margins(scores, labels):
    y = torch.tensor(labels)
    known = y != 2
    pred = scores.argmax(-1)
    missed = known & (pred == 2)
    # Explicit ties are not evidence of a preferred person.
    gap = (scores[:, 0]-scores[:, 1]) * (1-2*y)
    return dict(missed=int(missed.sum()), ahead=int((missed & (gap > 0)).sum()),
                ties=int((missed & (gap == 0)).sum()), behind=int((missed & (gap < 0)).sum()),
                all_known=int(known.sum()), ordered=int((known & (gap > 0)).sum()),
                invented=int((~known & (pred != 2)).sum()))


def audit():
    groups, bank, parent, weights, result = restore()
    control = layers.CONTROL
    selected = layers.study.KEYS.index(result['winner'])
    arms = dict(parent=(control, parent), matched=(control, weights[control]),
                selected=(selected, weights[selected]))
    stats = {}
    for group, record in result['report'].items():
        x, y = batch(bank, groups[group])
        stats[group] = {}
        for name, (i, weight) in arms.items():
            scores = x[:, i] @ weight
            if scores.argmax(-1).tolist() != record[name]['pred']:
                raise ValueError('Changed layer decisions')
            stats[group][name] = margins(scores, y)
    return dict(parent=PIN, script=digest(Path(__file__).read_bytes().replace(b'\r\n', b'\n')),
                stats=stats, synthetic=True, publishable=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--verify')
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = audit()
    if args.verify:
        if sha(args.output) != args.verify or read(args.output) != report:
            raise ValueError('Abstention audit drift')
    else:
        layers.save(args.output, report)
    print(sha(args.output))
    for group, scores in report['stats'].items():
        for name, values in scores.items():
            print(group, name, values)
