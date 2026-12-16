"""One CPU-only leave-grid-out check on archived synthetic training gradients."""
import argparse
import math
from pathlib import Path

from scripts import audit_spora_receipt_gradients as source

torch, audit = source.torch, source.audit
ROOT = source.BASE.parent/'spora-receipt-gradients-v1-20261216'
PIN = '6d770d52c3a23f7bb804bf39af029e2e47c642f112ccc0c800d3602b8749e197'
RANK = 4


def fit(groups, held, down):
    if len(groups) != 4 or held not in range(4):
        raise ValueError('Expected four training grids')
    train = sum(g for i, g in enumerate(groups) if i != held)
    width = train.size(1)
    positions = (torch.arange(width, dtype=torch.double)+0.5)*math.pi/width
    fixed = torch.cos(positions[:, None]*torch.arange(RANK))
    _, singular, vh = torch.linalg.svd(train, full_matrices=False)
    if singular[RANK-1] <= singular[RANK] or torch.linalg.matrix_rank(down) != RANK:
        raise ValueError('Ambiguous rank-four subspace')
    return train, dict(original=torch.linalg.qr(down.T).Q, fixed=torch.linalg.qr(fixed).Q,
                       calibrated=vh[:RANK].T)


def paired(scores):
    # Positive score means the signed preference loss decreases to first order.
    if len(scores) != 8 or not all(map(math.isfinite, scores)):
        raise ValueError('Incomplete fold')
    result = {}
    for name, own in [('own', True), ('other', False)]:
        pairs = [(scores[i], scores[j]) for i, j in source.edges(own) if i < 8]
        result[name] = sum(min(a, b) > 0 for a, b in pairs)
        # The preferred time flips only on own edges. Compare in a common time order.
        if own:
            result['own_shift'] = sum(a+b for a, b in pairs)/4
        else:
            result['other_drift'] = sum(abs(a-b) for a, b in pairs)/4
    return result


def measure(train, test, basis, samples):
    step = train @ basis
    step /= source.finite_norm(step)
    projected = test @ basis
    norm = source.finite_norm(test)
    cos = source.dot(step, projected)/norm
    scores = [source.dot(step, y.T @ (x @ basis)) for x, y in samples]
    # Independent order of multiplication; test each term before summing.
    for score, (x, y) in zip(scores, samples, strict=True):
        if not math.isclose(score, source.dot(y @ step, x @ basis), abs_tol=1e-10, rel_tol=1e-8):
            raise ValueError('Inconsistent projected derivative')
    if not math.isclose(sum(scores)/norm, cos, abs_tol=1e-10, rel_tol=1e-8):
        raise ValueError('Grid reduction mismatch')
    return dict(energy=source.dot(projected, projected)/norm**2, cosine=cos, **paired(scores))


def passes(folds):
    if len(folds) != 4:
        raise ValueError('Missing fold')
    for fold in folds:
        new = fold['calibrated']
        if new['cosine'] <= 0 or not new['own']:
            return False
        for control in (fold['original'], fold['fixed']):
            if (new['energy'] <= control['energy'] or new['own'] < control['own']
                    or new['other'] < control['other']):
                return False
    totals = {k: sum(f[k]['own'] for f in folds) for k in ('original', 'fixed', 'calibrated')}
    return totals['calibrated'] > max(totals['original'], totals['fixed'])


def evaluate(records, key, down):
    if len(records) != 32:
        raise ValueError('Expected 32 training records')
    samples = [(r['x'].double(), r['native'][key]['dy'].double()) for r in records]
    blocks = [samples[i:i+8] for i in range(0, 32, 8)]
    groups = [sum(y.T @ x for x, y in block) for block in blocks]
    folds = []
    for held, test in enumerate(groups):
        train, bases = fit(groups, held, down)
        folds.append({k: measure(train, test, b, blocks[held]) for k, b in bases.items()})
    return dict(folds=folds, passed=passes(folds))


def run(root, execute=None, verify=None):
    torch.set_num_threads(2)
    previous = audit.pinned_json(ROOT/'result.json', PIN)
    parent = audit.pinned_json(ROOT/'plan.json', previous['protocol']['plan'])
    if parent['script'] != audit.sha(Path(source.__file__)) or parent['prior'] != source.PRIOR:
        raise ValueError('Wrong source')
    plan = dict(script=audit.sha(Path(__file__)), parent=PIN, rank=RANK, folds=4, updates=0,
                controls=['original row space', 'first four DCT modes'],
                method='Top four right singular vectors of other three grid sums. Unit descent.',
                gate='Both projections: every fold beats both controls in energy, positive cosine, '
                     'at least one own pair, neither pair count worse, total own strictly better.')
    path = root/'plan.json'
    output = root/'result.json'
    if not execute and not verify:
        root.mkdir(exist_ok=False)
        source.study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(output, verify) if verify else None
    pin = execute or saved['plan']
    if audit.pinned_json(path, pin) != plan or (execute and set(root.iterdir()) != {path}):
        raise ValueError('Expected original plan and fresh run')
    records = source.load(ROOT/'factors.pt', previous['factors'])
    zero = source.load(source.BASE/'candidate/zero.pt', parent['zero'])
    results = {k: evaluate(records, k, zero[k+'.down'].double()) for k in source.NAMES}
    result = dict(plan=pin, results=results, passed=all(v['passed'] for v in results.values()))
    if saved is not None and saved != result:
        raise ValueError('Replay differs')
    if execute:
        source.study.save(output, result)
    print('Result', audit.sha(output), 'passed', result['passed'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute')
    mode.add_argument('--verify')
    run(**vars(parser.parse_args()))
