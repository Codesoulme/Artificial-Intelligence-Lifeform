"""Read-only paired gradient audit at the archived zero residual. Never run an optimizer."""
import argparse
from contextlib import ExitStack
import math
from pathlib import Path
import time

from scripts import train_spora_receipt_pairs as old

trial, study, audit, torch = old.trial, old.study, old.audit, old.torch
BASE = trial.runner.ROOT/'runs/research/spora-receipt-pairs-v1-20261216'
PRIOR = '6da2d0b400dc934f3e82df55e50100cb718983b3d83948e2461d1ed754bf72a7'
NAMES = ('q_proj', 'v_proj')
SCALE = 128


def prepare(tok):
    previous = audit.pinned_json(BASE/'candidate.json', PRIOR)
    pre = audit.pinned_json(BASE/'candidate/preflight.json', previous['preflight'])
    binding = previous['binding']
    if (binding != pre['binding'] or binding['trainer'] != audit.sha(Path(old.__file__))
            or old.cfg['layer'] != 23 or old.cfg['projections'] != list(NAMES)
            or old.cfg['rank'] != old.cfg['alpha'] or old.cfg['rank'] != 4):
        raise ValueError('Unexpected training conditions')
    _, examples = trial.checked(BASE, tok, binding['plan'])
    if len(examples) != 32 or len(previous['before']) != 32:
        raise ValueError('Incomplete training split')
    plan = dict(script=audit.sha(Path(__file__)), prior=PRIOR, binding=binding, zero=pre['zero'],
                inputs=study.sha(examples), model=audit.WEIGHT_SHA, scale=SCALE, cap=trial.runner.CAP,
                first_norm=pre['gradient'], synthetic=True, updates=0,
                review='Compare own vs unrelated cosines and cancellation for dense and up gradients. '
                       'Report rank-four capture vs isotropic expectation and spectral ceiling, '
                       'scaled-backward sensitivity, leave-one-training-grid-out directional agreement. '
                       'Reject drift, nonfinite values or chain-rule relative error above 1e-4.')
    return plan, examples, previous


def capture(model, params, example, baseline):
    seen = {}

    def record(module, args, output):
        if module in seen:
            raise ValueError('Repeated projection')
        seen[module] = (args[0], output)

    attn = model.model.layers[23].self_attn
    layers = [getattr(attn, key) for key in NAMES]
    with ExitStack() as stack:
        for layer in layers:
            stack.callback(layer.register_forward_hook(record).remove)
        scores = old.scores(model, example)
    if scores.tolist() != baseline or len(seen) != 2:
        raise ValueError('Frozen score or projection mismatch')
    x, outputs = zip(*(seen[layer] for layer in layers))
    if not torch.equal(*x):
        raise ValueError('Expected common attention input')
    loss = old.objective(scores, scores.detach())
    factors = dict(x=x[0].flatten(0, 1).detach().cpu(), scores=scores.detach().cpu())
    for label, scale in [('native', 1), ('scaled', SCALE)]:
        derivatives = torch.autograd.grad(loss*scale, [scores, *outputs, *params.values()],
                                          retain_graph=scale == 1)
        expected = scores.new_tensor([-1., 1.])*old.cfg['beta']/2
        torch.testing.assert_close(derivatives[0]/scale, expected)
        grads = dict(zip(params, derivatives[3:], strict=True))
        factors[label] = {}
        for key, dy in zip(NAMES, derivatives[1:3], strict=True):
            if torch.count_nonzero(grads[key+'.down']):
                raise ValueError('Down gradient must vanish at zero up')
            factors[label][key] = dict(dy=dy.flatten(0, 1).cpu(), up=grads[key+'.up'].cpu())
    return factors


def edges(own):
    # Each grid interleaves target 0 and 1 in the order 00, 10, 01, 11.
    for base in range(0, 32, 8):
        for target in (0, 1):
            bit = 2 if (target == 0) == own else 4
            for i in (target, target+6-bit):
                yield base+i, base+i+bit


def dot(a, b):
    return float(torch.dot(a.flatten(), b.flatten()))


def finite_norm(a):
    value = a.norm().item()
    if not 0 < value < math.inf:
        raise ValueError('Nonfinite or zero gradient')
    return value


def geometry(gradients):
    if len(gradients) != 32:
        raise ValueError('Incomplete gradient grid')
    norms = [finite_norm(g) for g in gradients]
    grids = [sum(gradients[i:i+8]) for i in range(0, 32, 8)]
    total = sum(grids)
    result = dict(sum_ratio=float(total.norm())/sum(norms), norm_sum=sum(norms),
                  sum_norm=float(total.norm()))
    for label, own in [('own', True), ('other', False)]:
        cosines, ratios = [], []
        for i, j in edges(own):
            cosines.append(dot(gradients[i], gradients[j])/(norms[i]*norms[j]))
            ratios.append(float((gradients[i]+gradients[j]).norm())/(norms[i]+norms[j]))
        result[label] = dict(mean_cos=sum(cosines)/16, negative=sum(v < 0 for v in cosines),
                             mean_ratio=sum(ratios)/16, cosines=cosines, ratios=ratios)
    # Both the queried and the distractor activity are excluded together.
    result['cross_grid'] = []
    for i, grid in enumerate(grids):
        other = total-grid
        denom = float(grid.norm())*float(other.norm())
        result['cross_grid'].append(dot(grid, other)/denom if denom else None)
    return result, total


def dense(x, entry, down, scale):
    dy = entry['dy'].double()/scale
    full = dy.T @ x.double()
    up = entry['up'].double()/scale
    error = float((full @ down.T-up).norm())/finite_norm(up)
    if not math.isfinite(error) or error > 1e-4:
        raise ValueError('Projection derivative violates chain rule')
    return full, up, error


def alignment(full, up, down):
    # Compare in weight space, not between vectors of different dimensions.
    basis = torch.linalg.qr(down.T, mode='reduced').Q
    norm = finite_norm(full)
    lifted = up @ down
    singular = torch.linalg.svdvals(full)
    rank = down.shape[0]
    captured = full @ basis
    return dict(retained=dot(captured, captured)/norm**2,
                isotropic=rank/down.shape[1], ceiling=float(singular[:rank].square().sum())/norm**2,
                lifted_cos=dot(lifted, full)/(finite_norm(lifted)*norm))


def summarize(records, zero, final, plan, previous, examples):
    if len(records) != 32 or len(examples) != 32:
        raise ValueError('Incomplete capture')
    for i, (record, (prefix, pair)) in enumerate(zip(records, examples, strict=True)):
        if (record['scores'].tolist() != previous['before'][i]
                or record['x'].shape != (2*(len(prefix)+len(pair[0])-1), 1536)):
            raise ValueError('Wrong training record')
    first = math.sqrt(sum(dot(records[0]['native'][k]['up'].double(),
                              records[0]['native'][k]['up'].double()) for k in NAMES))
    if not math.isclose(first, plan['first_norm'], rel_tol=1e-5):
        raise ValueError('Preflight gradient not reproduced')
    results = {}
    for name in NAMES:
        down = zero[name+'.down'].double()
        if zero[name+'.up'].count_nonzero() or torch.linalg.matrix_rank(down) != 4:
            raise ValueError('Invalid initialization')
        full, up, errors, changes = [], [], [], []
        for row in records:
            g, u, error = dense(row['x'], row['native'][name], down, 1)
            scaled, _, scaled_error = dense(row['x'], row['scaled'][name], down, SCALE)
            full.append(g)
            up.append(u)
            errors.extend((error, scaled_error))
            changes.append(float((scaled-g).norm())/finite_norm(g))
        raw, total = geometry(full)
        local, local_total = geometry(up)
        delta = final[name+'.up'].double() @ final[name+'.down'].double()
        cosine = -dot(delta, total)/(finite_norm(delta)*finite_norm(total))
        results[name] = dict(full=raw, up=local, error=max(errors), scale_max=max(changes),
                             actual_descent_cos=cosine, linear_loss_change=dot(delta, total)/32,
                             scale_mean=sum(changes)/32, **alignment(total, local_total, down))
        del full, up
    return results


def load(path, pin):
    if audit.sha(path) != pin:
        raise ValueError('Changed tensor bundle')
    return torch.load(path, map_location='cpu', weights_only=True)


def run(root, generate=None, verify=None):
    start = time.perf_counter()
    tok = trial.setup()
    plan, examples, previous = prepare(tok)
    path, output, bundle = root/'plan.json', root/'result.json', root/'factors.pt'
    if not generate and not verify:
        root.mkdir(exist_ok=False)
        study.save(path, plan)
        print('Plan', audit.sha(path))
        return
    saved = audit.pinned_json(output, verify) if verify else None
    pin = generate or saved['protocol']['plan']
    protocol = trial.runner.manifest(pin)
    if plan != audit.pinned_json(path, pin) or (saved and saved['protocol'] != protocol):
        raise ValueError('Changed plan or runtime')
    zero_path = BASE/'candidate/zero.pt'
    zero = load(zero_path, plan['zero'])
    final = load(BASE/'candidate/residual.pt', previous['adapter'])
    if generate:
        if set(root.iterdir()) != {path}:
            raise FileExistsError('Fresh plan required')
        model = trial.runner.load_model()
        records = []
        with old.attach(model) as params:
            old.restore(params, zero_path, plan['zero'])
            for i, example in enumerate(examples):
                records.append(capture(model, params, example, previous['before'][i]))
                if (i+1) % 8 == 0:
                    print('Captured', i+1, 'peak', torch.cuda.max_memory_allocated(), flush=True)
            if any(not torch.equal(p.detach().cpu(), zero[k]) or p.grad is not None for k, p in params.items()):
                raise ValueError('Parameters or gradients retained changes')
        if (old.evaluate(model, examples).tolist() != previous['before']
                or any(p.requires_grad for p in model.parameters())):
            raise ValueError('Parent replay failed')
        peak = torch.cuda.max_memory_allocated()
        del model, params
        torch.cuda.empty_cache()
        with bundle.open('xb') as stream:
            torch.save(records, stream)
        factors = audit.sha(bundle)
    else:
        peak, factors = saved['peak'], saved['factors']
        records = load(bundle, factors)
    if not 0 < peak <= plan['cap']:
        raise ValueError('Allocation budget exceeded')
    summary = summarize(records, zero, final, plan, previous, examples)
    if saved and summary != saved['summary']:
        raise ValueError('Reduction mismatch')
    for name, row in summary.items():
        print(name, {k: v for k, v in row.items() if k not in ('full', 'up')})
        for view in ('full', 'up'):
            stats = row[view]
            print(view, stats['sum_ratio'], stats['cross_grid'])
            for label in ('own', 'other'):
                print(label, *(stats[label][k] for k in ('mean_cos', 'negative', 'mean_ratio')))
    audit.check_files()
    if (audit.sha(path) != pin or audit.sha(bundle) != factors or prepare(tok)[0] != plan
            or audit.sha(zero_path) != plan['zero'] or audit.sha(BASE/'candidate/residual.pt') != previous['adapter']):
        raise ValueError('Changed inputs')
    if generate:
        study.save(output, dict(protocol=protocol, factors=factors, summary=summary, peak=peak,
                                seconds=time.perf_counter()-start))
    print('Result', audit.sha(output))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--generate')
    mode.add_argument('--verify')
    run(**vars(cli.parse_args()))
