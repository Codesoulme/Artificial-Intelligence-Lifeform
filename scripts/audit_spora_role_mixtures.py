"""Compute exact three-class score mixture limits for the frozen add12 snapshot."""
import argparse
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import torch

from scripts import audit_spora_role_coverage as coverage

prior, trial = coverage.prior, coverage.trial
PIN = '472a357636f19cc412d7cc7ddc990bbc69baf540202a14ce8433f79ef0884682'


def crossing(a, b):
    if a*b >= 0:
        return None
    return a / (a-b)


def margin(rows, target):
    """Maximize the smaller of the target's two margins. Keep first-index tie semantics."""
    if target not in range(3) or not rows or any(len(row) != 3 for row in rows):
        raise ValueError('Expected nonempty three-class scores')
    others = [i for i in range(3) if i != target]
    points = [(Fraction(r[target])-Fraction(r[others[0]]), Fraction(r[target])-Fraction(r[others[1]]))
              for r in rows]
    # A northeast boundary optimum is a vertex or on a segment crossing the diagonal.
    candidates = list(points)
    for (a, b), (c, d) in combinations(points, 2):
        t = crossing(a-b, c-d)
        if t is not None:
            candidates.append((a+t*(c-a), b+t*(d-b)))
    best = max(map(min, candidates))
    possible = any(all(v > 0 or (v == 0 and target < j) for v, j in zip(point, others))
                   for point in candidates)
    # Dual: minimize the largest weighted margin across readers on the unit interval.
    weights = [0, 1]
    for (a, b), (c, d) in combinations(points, 2):
        t = crossing(a-c, b-d)
        if t is not None:
            weights.append(t)
    bound = min(max(a+w*(b-a) for a, b in points) for w in weights)
    if bound != best:
        raise ValueError('Primal and dual limits disagree')
    return best, possible


def score(rows, target):
    value, possible = margin(rows, target)
    single = any(max(range(3), key=row.__getitem__) == target for row in rows)
    common = any(all(r[j] > r[target] or (j < target and r[j] == r[target]) for r in rows)
                 for j in range(3) if j != target)
    if (single and not possible) or (possible and common):
        raise ValueError('Mixture contradicts endpoint dominance')
    return dict(single=single, mixture=possible, strict=value > 0, tied=value == 0,
                shared_blocker=common, tiny=abs(value) <= Fraction(1, 10**6))


def run():
    path = trial.DATA/'spora-role-coverage-v2-20261216.json'
    previous = trial.pinned(path, PIN)
    params, examples, old = prior.subsets.probe.inputs()
    tests = prior.load_cases(params, old)
    support, _ = prior.historical_units(params, examples, tests)
    model = prior.units.separate.IndependentRoles(*params)
    model.refresh(support)
    matrices, pools, blends = [], [], []
    for _, x, y in tests:
        base = x @ model.base
        selected = model.read(x)
        logits = torch.stack([base, *(base+bank.read(x) for _, bank in model.units.values())])
        gate = (model.keys @ x) > ((model.anchors @ x).max()+1e-6)
        valid = torch.cat([torch.tensor([True]), gate])
        matrices.append((logits.argmax(1), valid, torch.tensor(selected['single']), torch.tensor(y)))
        pools.append(logits[valid].tolist())
        blends.append(selected['blend'])
    inputs = [torch.stack(v) for v in zip(*matrices, strict=True)]
    if [trial.digest(v.numpy().tobytes()) for v in inputs] != previous['matrices']:
        raise ValueError('Coverage population or outputs changed')
    _, _, current, labels = inputs
    records = []
    for pool, y, pred, blend in zip(pools, labels.tolist(), current.tolist(), blends, strict=True):
        active = pool[1:] or pool
        row = dict(current=pred == y, blend=blend == y, changed=pred != blend, multiple=len(active) > 1)
        for name, choices in [('active', active), ('parent_allowed', pool)]:
            result = score(choices, y)
            if (pred == y and not result['single']) or (blend == y and not result['mixture']):
                raise ValueError('Observed answer exceeds exact ceiling')
            row.update({name+'_'+key: value for key, value in result.items()})
        records.append(row)
    summary = {}
    for group, selected in [('all', range(3)), ('first', [0]), ('second', [1]), ('unresolved', [2])]:
        rows = [r for r, y in zip(records, labels.tolist(), strict=True) if y in selected]
        summary[group] = dict(total=len(rows), **{key: sum(r[key] for r in rows) for key in records[0]})
    if summary['all']['parent_allowed_single'] != previous['summary']['scores']['total']['eligible']:
        raise ValueError('Changed eligible baseline')
    return dict(parent=PIN, synthetic=True, publishable=False, summary=summary,
                script=trial.digest(Path(__file__).read_bytes().replace(b'\r\n', b'\n')),
                scores=trial.digest(torch.tensor([r for pool in pools for r in pool], dtype=torch.float32).numpy().tobytes()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('result', type=Path)
    cli.add_argument('--verify', metavar='RESULT_SHA')
    args = cli.parse_args()
    torch.set_num_threads(2)
    result = run()
    if args.verify:
        if trial.pinned(args.result, args.verify) != result:
            raise ValueError('Mixture audit changed')
    else:
        prior.topics.save(args.result, result)
    print(coverage.history.sha(args.result), result['summary'])


if __name__ == '__main__':
    main()
