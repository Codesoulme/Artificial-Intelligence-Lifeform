"""Exhaustive synthetic subset replay; masks are not grants or training proposals."""
import argparse
from math import factorial
from pathlib import Path

import torch

from scripts import audit_spora_feedback_trajectory as prior
from spora.research_relation_chain import encode_associations

probe = prior.probe
HISTORY = '04afefb1de61c0ccbe52f14d5aab34119cebf7b18f9e30fab7fdb73a705ab523'
ABLATION = '651fa3d90e48651fc21dd62d49e66c9891dcae047f30c43c8e31c4d6a3aac573'


def children(mask):
    return [mask ^ (1 << i) for i in range(mask.bit_length()) if mask & (1 << i)]


def summarize(rows, gold, n):
    if len(rows) != 1 << n or any(row['mask'] != i for i, row in enumerate(rows)):
        raise ValueError('Incomplete or unordered subset lattice')
    y = torch.tensor(gold)
    keys = torch.tensor([r['key'] for r in rows])
    raw = torch.tensor([r['raw'] for r in rows])
    sizes = torch.tensor([i.bit_count() for i in range(len(rows))])
    edges = [(i, j) for i in range(len(rows)) for j in children(i)]
    src, dst = torch.tensor(edges).T
    if ((keys[src] < 0) & (keys[dst] >= 0)).any():
        raise ValueError('Removing a key cannot open the gate')
    result = dict(states=len(rows), edges=len(edges), orders=factorial(n))
    for arm in ('local', 'nearest'):
        answers = torch.tensor([r[arm] for r in rows])
        if answers.shape != (len(rows), len(gold)) or keys.shape != answers.shape or raw.shape != answers.shape:
            raise ValueError('Incomplete decisions')
        right = answers == y
        stable = right[0] & right[-1]
        bad = stable & ~right
        hit = bad.any(1).tolist()
        # Count clean paths to the empty set, excluding every path through any failed state.
        clean = [1]
        for i in range(1, len(rows)):
            clean.append(0 if hit[i] else sum(clean[j] for j in children(i)))
        entering = right[src] & bad[dst]
        unchanged = keys[src] == keys[dst]
        levels = []
        for k in range(n+1):
            at = sizes == k
            failures = bad[at]
            levels.append(dict(kept=k, states=int(at.sum()), affected=int(failures.any(1).sum()),
                               losses=int(failures.sum()), wrong_person=int((failures & (answers[at] != 2)).sum()),
                               all_wrong_person=int((~right[at] & (answers[at] != 2)).sum()),
                               enabled=int((keys[at] >= 0).sum()), minimum=int(right[at].sum(1).min())))
        result[arm] = dict(endpoint_correct=int(stable.sum()), affected=sum(hit),
                           affected_orders=factorial(n)-clean[-1], levels=levels,
                           by_question=bad.sum(0).tolist(), new_loss_edges=int(entering.any(1).sum()),
                           new_losses=int(entering.sum()), same_key=int((entering & unchanged).sum()),
                           changed_key=int((entering & ~unchanged & (keys[dst] >= 0)).sum()),
                           disabled=int((entering & (keys[dst] < 0)).sum()),
                           raw_changed=int((entering & (raw[src] != raw[dst])).sum()))
    return result


def replay(params, examples, tests, *, independent=False):
    base, anchors, features = params
    n = len(examples)
    order = sorted(range(n), key=lambda i: examples[i][1])
    x = torch.stack([features[e[1]] for e in examples])
    labels = torch.tensor([e[3] for e in examples])
    q = torch.cat([torch.stack([v for _, v, _ in tests]), anchors, x])
    # The protected space depends only on the parent, never on the retained examples.
    a = anchors.double().T
    if independent:
        x, q, anchors, base = (v.double() for v in (x, q, anchors, base))
        fit = torch.linalg.lstsq(a, x.T, driver='gelsd', rcond=1e-8/torch.linalg.norm(a, 2).item())
        residual = x - (a @ fit.solution).T
    else:
        _, s, vh = torch.linalg.svd(a.T, full_matrices=False)
        basis = vh[s > 1e-8]
        residual = (x.double() - x.double() @ basis.T @ basis).float()
    norm = residual.norm(dim=1, keepdim=True)
    if (norm <= 1e-5).any() or not torch.isfinite(norm).all():
        raise ValueError('Degenerate feature')
    target = (torch.eye(3, dtype=x.dtype)[labels] - x @ base) / norm
    original = q @ base
    parent = original.argmax(1)
    threshold = (q @ anchors.T).amax(1) + 1e-6
    similarity = q @ x.T
    rows = []
    for mask in range(1 << n):
        keep = [i for i in order if mask & (1 << i)]
        if not keep:
            local = nearest = raw = parent
            key = torch.full_like(parent, -1)
        else:
            idx = torch.tensor(keep)
            best, pos = similarity[:, idx].max(1)
            enabled = best > threshold
            key = torch.where(enabled, idx[pos], -1)
            nearest = torch.where(enabled, labels[idx[pos]], parent)
            if independent:
                unit = residual[idx]/norm[idx]
                gram = unit @ unit.T + 0.001*torch.eye(len(idx), dtype=x.dtype)
                coeff = torch.cholesky_solve(target[idx], torch.linalg.cholesky(gram))
                delta = (q @ unit.T) @ coeff
            else:
                delta = encode_associations(residual[idx], target[idx], ridge=.001).read(q)
            raw = (original + delta).argmax(1)
            local = torch.where(enabled, raw, parent)
            if not torch.equal(local[-n:][idx], labels[idx]):
                raise ValueError(f'Lost active label at {mask}')
        if not torch.equal(local[len(tests):-n], parent[len(tests):-n]):
            raise ValueError(f'Changed protected decision at {mask}')
        rows.append(dict(mask=mask, **{k: v[:len(tests)].tolist() for k, v in
                                      [('local', local), ('nearest', nearest), ('key', key), ('raw', raw)]}))
    return rows


def crosscheck(rows, gold):
    trajectory = prior.pinned(prior.DATA/'spora-feedback-trajectory-v1-20261216.json', HISTORY)
    ablation = prior.pinned(prior.DATA/'spora-reviewed-roles-v1-20261215/influence.json', ABLATION)
    full = len(rows)-1
    for action in ('allow', 'withdraw'):
        masks = [(1 << k)-1 for k in range(13)]
        for arm in ('local', 'nearest'):
            seq = [rows[m if action == 'allow' else full ^ m][arm] for m in masks]
            if prior.stability(seq, gold) != trajectory['roles'][action][arm]:
                raise ValueError('Signed trajectory mismatch')
    for old in ablation['rows']:
        mask = full - sum(1 << i for i in old['removed'])
        pred = rows[mask]['local']
        changed = [i for i, p in enumerate(pred) if p != rows[-1]['local'][i]]
        if changed != old['changed'] or [pred[i] for i in ablation['focus']] != old['refit']:
            raise ValueError('Historical ablation mismatch')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('--verify')
    args = cli.parse_args()
    torch.set_num_threads(2)
    params, examples, tests = probe.inputs()
    gold = [y for _, _, y in tests]
    rows = replay(params, examples, tests, independent=bool(args.verify))
    crosscheck(rows, gold)
    result = dict(synthetic=True, publishable=False, script=probe.file_sha256(__file__),
                  parents=[probe.PIN, HISTORY, ABLATION], gold=gold, rows=rows,
                  summary=summarize(rows, gold, len(examples)))
    if args.verify:
        if prior.pinned(args.output, args.verify) != result:
            raise ValueError('Independent subset mismatch')
    else:
        probe.save(args.output, result)
    print(probe.file_sha256(args.output))
    for arm in ('local', 'nearest'):
        print(arm, {k: v for k, v in result['summary'][arm].items() if k != 'levels'})


if __name__ == '__main__':
    main()
