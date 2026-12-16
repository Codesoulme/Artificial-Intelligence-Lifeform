"""Independent double-precision role replay on the scheduled synthetic feature subsets."""
import argparse
from pathlib import Path

import torch

from scripts import audit_spora_feedback_trajectory as trial


def solve(params, examples, tests):
    base, anchors, features = params
    queries = torch.stack([x for _, x, _ in tests]).double()
    original = queries @ base.double()
    parent = original.argmax(1)
    if not examples:
        return parent, parent, torch.zeros_like(parent, dtype=torch.bool), original
    keys = torch.stack([features[e[1]] for e in examples]).double()
    labels = torch.tensor([e[3] for e in examples])
    similarity, indices = (queries @ keys.T).max(1)
    enabled = similarity > (queries @ anchors.double().T).max(1).values + 1e-6
    # Least-squares removal of the anchor space, then Cholesky instead of a general solve.
    a = anchors.double().T
    cutoff = 1e-8/torch.linalg.norm(a, 2).item()
    coeff = torch.linalg.lstsq(a, keys.T, driver='gelsd', rcond=cutoff).solution
    residual = keys - (a @ coeff).T
    sizes = residual.norm(dim=1, keepdim=True)
    if (sizes <= 1e-5).any():
        raise ValueError('Zero residual in frozen feature set')
    unit = residual/sizes
    targets = (torch.eye(3, dtype=torch.double)[labels] - keys @ base.double())/sizes
    chol = torch.linalg.cholesky(unit @ unit.T + 0.001*torch.eye(len(keys), dtype=torch.double))
    scores = original + (queries @ unit.T) @ torch.cholesky_solve(targets, chol)
    local = torch.where(enabled, scores.argmax(1), parent)
    return local, torch.where(enabled, labels[indices], parent), enabled, scores


def check(saved):
    if saved['parents'] != [trial.VENUE, trial.ROLE, trial.REVIEW] or saved['script'] != trial.probe.file_sha256(trial.__file__):
        raise ValueError('Wrong experiment')
    params, examples, tests = trial.probe.inputs()
    gold = torch.tensor([y for _, _, y in tests])
    for action in ('allow', 'withdraw'):
        history = []
        for i in range(13):
            keep = examples[:i] if action == 'allow' else examples[i:]
            support = dict(sorted((frame, (y, ())) for _, frame, _, y in keep))
            reader = trial.probe.roles.LocalRoles(*params, support)
            actual = [reader.read(x) for _, x, _ in tests]
            result = solve(params, keep, tests)
            if (result[0].tolist() != [p['local'] for p in actual]
                    or result[1].tolist() != [p['nearest'] for p in actual]
                    or result[2].tolist() != [p['nearest_key'] is not None for p in actual]):
                raise ValueError('Independent per-item mismatch')
            history.append(result)
        for k, arm in enumerate(('local', 'nearest')):
            answers = torch.stack([r[k] for r in history])
            right = answers == gold
            endpoints = right[0] & right[-1]
            errors = ~right & endpoints
            expected = dict(correct=right.sum(1).tolist(), endpoint_correct=int(endpoints.sum()),
                            failures=[x.nonzero().flatten().tolist() for x in errors],
                            transient=errors.any(0).nonzero().flatten().tolist(),
                            wrong_assignment=((~right) & (answers != 2)).sum(1).tolist())
            if expected != saved['roles'][action][arm]:
                raise ValueError('Independent trajectory mismatch')
    print('Verified per-item and aggregate trajectories. Local transient cases during withdrawal:')
    for i in saved['roles']['withdraw']['local']['transient']:
        print('index', i, 'gold', int(gold[i]))
        for step, (local, nearest, enabled, scores) in enumerate(history):
            print(step, 'local', int(local[i]), 'nearest', int(nearest[i]), 'gate', bool(enabled[i]),
                  'ungated', int(scores[i].argmax()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('pin')
    args = parser.parse_args()
    torch.set_num_threads(2)
    check(trial.pinned(args.result, args.pin))
