"""Cross-check signed gradient geometry from token factors without forming weight gradients."""
import argparse
import math
from pathlib import Path

from scripts import audit_spora_receipt_gradients as study

torch = study.torch


def gram(xs, ys):
    # <Yi.T Xi, Yj.T Xj> = sum((Xi Xj.T) * (Yi Yj.T)).
    if not xs or len(xs) != len(ys):
        raise ValueError('Mismatched factors')
    result = torch.empty((len(xs), len(xs)), dtype=torch.double)
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        if x.ndim != 2 or y.ndim != 2 or not x.size(0) or x.size(0) != y.size(0):
            raise ValueError('Mismatched token dimensions')
        for j in range(i+1):
            result[i, j] = result[j, i] = ((x @ xs[j].T)*(y @ ys[j].T)).sum()
    return result


def close(actual, expected):
    if not math.isclose(float(actual), expected, abs_tol=1e-9, rel_tol=1e-8):
        raise ValueError(f'Inconsistent statistic: {actual} versus {expected}')


def verify_geometry(matrix, rows, expected):
    if matrix.shape != (32, 32) or len(rows) != 32 or len(expected['cross_grid']) != 4:
        raise ValueError('Incomplete grid')
    norms = matrix.diagonal().sqrt()
    if not (torch.isfinite(matrix).all() and (norms > 0).all()):
        raise ValueError('Invalid gradient')
    close(norms.sum(), expected['norm_sum'])
    close(matrix.sum().sqrt(), expected['sum_norm'])
    close(matrix.sum().sqrt()/norms.sum(), expected['sum_ratio'])
    masks = torch.eye(4, dtype=torch.double).repeat_interleave(8, dim=1)
    for i, mask in enumerate(masks):
        other = 1-mask
        cross = mask @ matrix @ other
        denom = ((mask @ matrix @ mask)*(other @ matrix @ other)).sqrt()
        reference = expected['cross_grid'][i]
        if denom == 0 or reference is None:
            if denom != 0 or reference is not None:
                raise ValueError('Undefined cross-grid cosine mismatch')
        else:
            close(cross/denom, reference)
    found = {'own': [], 'other': []}
    for i, a in enumerate(rows):
        for j in range(i+1, len(rows)):
            b = rows[j]
            if a['action'] != b['action']:
                continue
            if abs(a['question'].count('执行成功')-b['question'].count('执行成功')) != 1:
                continue
            label = 'own' if a['positive'] != b['positive'] else 'other'
            cosine = matrix[i, j]/(norms[i]*norms[j])
            ratio = (matrix[i, i]+2*matrix[i, j]+matrix[j, j]).sqrt()/(norms[i]+norms[j])
            found[label].append((float(cosine), float(ratio)))
    for key, values in found.items():
        if len(values) != 16:
            raise ValueError('Invalid action pairs')
        target = expected[key]
        reference = list(zip(target['cosines'], target['ratios'], strict=True))
        for (c, r), (tc, tr) in zip(sorted(values), sorted(reference), strict=True):
            close(c, tc)
            close(r, tr)
        close(sum(c for c, _ in values)/16, target['mean_cos'])
        close(sum(r for _, r in values)/16, target['mean_ratio'])
        close(sum(c < 0 for c, _ in values), target['negative'])


def run(root, pin):
    torch.set_num_threads(2)
    saved = study.audit.pinned_json(root/'result.json', pin)
    plan = study.audit.pinned_json(root/'plan.json', saved['protocol']['plan'])
    prior = study.audit.pinned_json(study.BASE/'candidate.json', study.PRIOR)
    training = study.audit.pinned_json(study.BASE/'plan.json', prior['binding']['plan'])
    if plan['prior'] != study.PRIOR or plan['binding'] != prior['binding']:
        raise ValueError('Wrong parent')
    rows = [row for i in range(4) for row in training['rows'][f'train{i}']]
    zero = study.load(study.BASE/'candidate/zero.pt', plan['zero'])
    final = study.load(study.BASE/'candidate/residual.pt', prior['adapter'])
    records = study.load(root/'factors.pt', saved['factors'])
    xs = [r['x'].double() for r in records]
    for key in ('q_proj', 'v_proj'):
        stats = saved['summary'][key]
        ys = [r['native'][key]['dy'].double() for r in records]
        matrix = gram(xs, ys)
        verify_geometry(matrix, rows, stats['full'])
        low = torch.stack([r['native'][key]['up'].flatten().double() for r in records])
        verify_geometry(low @ low.T, rows, stats['up'])
        a = zero[key+'.down'].double()
        u = torch.stack([y.T @ (x @ a.T) for x, y in zip(xs, ys, strict=True)]).sum(0)
        projected = torch.linalg.solve(a @ a.T, u.T)
        close((u*projected.T).sum()/matrix.sum(), stats['retained'])
        b, d = final[key+'.up'].double(), final[key+'.down'].double()
        inner = sum(((y @ b)*(x @ d.T)).sum() for x, y in zip(xs, ys, strict=True))
        close(inner/32, stats['linear_loss_change'])
        close(-inner/(matrix.sum()*((b.T @ b)*(d @ d.T)).sum()).sqrt(), stats['actual_descent_cos'])
        print(key, 'verified token Gram, outcome pairs, held grids, retained energy and final projection')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('pin')
    args = cli.parse_args()
    run(args.root, args.pin)
