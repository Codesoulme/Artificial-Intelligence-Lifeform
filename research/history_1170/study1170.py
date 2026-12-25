"""T1170. Fit an Elman network on short histories of delivered probe outcomes."""
import argparse
import gzip
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'speed_1169'))
import experiment as old  # sets single-thread limits before importing NumPy
import numpy as np
from person import Backbone, Person, public_seed, digest, encode

METHODS = ('counter', 'latest', 'bayes', 'frequency', 'masked', 'rnn')
KEYS = [15, 37, 72, 79, 88, 93, 12, 28, 54, 66]
CONTROL = [2, 3, 2, 3]


def guard():
    old.guard()
    if (HERE / 'STOP').exists():
        raise RuntimeError('STOP')


def step(h, bit):
    # Leading 1 followed by at most four bits, oldest first.
    return np.where(h < 16, h * 2 + bit, 16 + (h % 8) * 2 + bit)


def histories(kinds, answers):
    n = len(kinds)
    out = np.ones((n, 24, 2), dtype=int)
    for t in range(3, 24):
        out[:, t] = out[:, t-1]
        j = t-3
        row = np.arange(n), t, kinds[:, j]
        out[row] = step(out[row], answers[:, j])
    return out


def features(codes):
    # Left padding is a no-op. Each symbol is -1 or +1.
    x = np.zeros((4, len(codes), 1))
    for i, h in enumerate(codes):
        bits = bin(int(h))[3:]
        if bits:
            x[-len(bits):, i, 0] = [2*int(b)-1 for b in bits]
    return x


def forward(p, kind, x):
    initial, recurrent, inp, bias, output, intercept = p
    hidden = [np.tanh(initial[kind])]
    for v in x:
        z = hidden[-1] @ recurrent + v * inp + bias
        hidden.append(np.where(v != 0, np.tanh(z), hidden[-1]))
    logits = hidden[-1] @ output + intercept
    return logits, hidden


def train(count, positives):
    rng = np.random.default_rng(1170)
    params = [rng.normal(0, .25, s) for s in [(2, 6), (6, 6), (6,), (6,), (6,), (1,)]]
    kind = np.repeat([0, 1], 31)
    x = features(list(range(1, 32))*2)
    n, y = count[:, 1:].ravel(), positives[:, 1:].ravel()
    assert n.sum() == 512*24

    def objective():
        z, h = forward(params, kind, x)
        prob = 1 / (1 + np.exp(-z))
        loss = np.sum(n*np.logaddexp(0, z)-y*z)/n.sum()
        grad = [np.zeros_like(a) for a in params]
        delta = (n*prob-y)/n.sum()
        grad[4][:] = h[-1].T @ delta
        grad[5][:] = delta.sum()
        dh = delta[:, None]*params[4]
        for t in reversed(range(4)):
            dz = dh * (1-h[t+1]**2) * (x[t] != 0)
            grad[1] += h[t].T @ dz
            grad[2] += (x[t]*dz).sum(0)
            grad[3] += dz.sum(0)
            dh = dz @ params[1].T + dh * (x[t] == 0)
        np.add.at(grad[0], kind, dh*(1-h[0]**2))
        return float(loss), grad

    loss0, grad = objective()
    errors = []
    for a, g in zip(params, grad):
        for i in np.ndindex(a.shape):
            value = a[i]
            a[i] = value + 1e-5
            plus = objective()[0]
            a[i] = value - 1e-5
            minus = objective()[0]
            a[i] = value
            errors.append(abs((plus-minus)/2e-5-g[i]))
    assert max(errors) < 1e-7
    m, v = [[np.zeros_like(a) for a in params] for _ in range(2)]
    for t in range(1, 401):
        if t % 100 == 0:
            guard()
        _, grad = objective()
        for i, g in enumerate(grad):
            m[i] = .9*m[i] + .1*g
            v[i] = .999*v[i] + .001*g*g
            params[i] -= .025*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t))+1e-8)
    return dict(weights=[a.tolist() for a in params], grad_max=float(max(errors)),
                loss=[loss0, objective()[0]], parameters=len(errors))


def fit():
    ws = old.worlds(range(217100, 217612))
    k, y = old.ledger(ws, 'alternate', [old.BRANCHES[i%4] for i in range(512)])[-1]
    code = np.take_along_axis(histories(k, y), k[:, :, None], axis=2)[:, :, 0]
    count = np.zeros((2, 32), int)
    yes = np.zeros_like(count)
    np.add.at(count, (k, code), 1)
    np.add.at(yes, (k, code), y)
    losses = old.train_error((k, y), old.GRID, True)
    started = time.perf_counter()
    r = train(count, yes)
    seconds = time.perf_counter() - started
    r.update(count=count.tolist(), yes=yes.tolist(), grid=old.GRID, losses=losses.tolist(),
             bayes=old.GRID[int(losses.argmin())], data=digest([k.tolist(), y.tolist()]))
    return r, seconds


def rnn(codes, fit):
    kind = np.broadcast_to(np.arange(2), codes.shape).ravel()
    z, _ = forward([np.array(a) for a in fit['weights']], kind, features(codes.ravel()))
    return (1/(1+np.exp(-z))).reshape(codes.shape)


def evaluate(labels, fit):
    code = histories(*labels)
    index = np.arange(2), code
    count, yes = np.array(fit['count']), np.array(fit['yes'])
    levels = np.stack(list(old.iterate(*labels, tables=[[old.BASE]*2])), 1)[..., 0]
    prob = np.stack(list(old.iterate(*labels, grid=[fit['bayes']])), 1)[..., 0]
    short = np.where(code == 1, 1, 2 + code % 2)
    return code, dict(counter=levels, latest=code % 2, bayes=prob,
                      frequency=(yes[index]+1)/(count[index]+2), masked=rnn(short, fit), rnn=rnn(code, fit))


def interventions(fit):
    codes = np.arange(16, 32)[:, None].repeat(2, axis=1)
    a, b = rnn(codes, fit), rnn(codes ^ 14, fit)
    return dict(original=a.tolist(), flipped=b.tolist(), changes=int(((a >= .5) != (b >= .5)).sum()),
                max_delta=float(abs(a-b).max()))


def digits(h):
    return [h//16, h//4 % 4, h % 4]


def read(p):
    rows = p.directions(KEYS).tolist()
    assert rows[6:] == CONTROL
    codes = np.asarray(rows[:6]).reshape(2, 3) @ [16, 4, 1]
    assert np.all((codes >= 1) & (codes <= 31))
    return codes


def snapshot(p):
    state = p.state()
    return dict(state=state, sha=digest(state))


def live(seed, k, m, q, hits, fit, codes, reference):
    b = Backbone(public_seed(seed))
    p = Person('core', seed, b)
    p.lesson(KEYS, digits(1)*2 + CONTROL)
    trace = [snapshot(p)]
    for t in range(24):
        guard()
        prior = read(p)
        if t >= 3:
            j = t-3
            c = int(k[j, q[j]])
            h = int(step(prior[c], hits[j]))
            if h != prior[c]:
                p.lesson(KEYS[c*3:c*3+3], digits(h))
        now = read(p)
        pred = m[t] ^ (rnn(now, fit)[k[t]] < .5)
        trace.append(dict(**snapshot(p), codes=now.tolist(), pred=pred.tolist()))
    return dict(seed=seed, trace=trace, keys=KEYS, shared=b.size+b.index_size,
                personal=p.gate.nbytes+p.places.nbytes,
                mismatch=int(np.count_nonzero(reference != np.array([s['pred'] for s in trace[1:]]))),
                code_errors=int(np.count_nonzero(codes != np.array([s['codes'] for s in trace[1:]]))))


def criteria(scores, n, demo, intervention):
    samples = np.random.default_rng(1170).integers(n, size=(5000, n))
    get = lambda branch, method: np.array(scores['alternate/'+branch+'/'+method])
    pooled = {m: sum(get(b, m)[:, 1] for b in old.BRANCHES) for m in METHODS}
    tests = {}
    for method in METHODS[:-1]:
        diff = pooled['rnn'] - pooled[method]
        ci = np.quantile(diff[samples].mean(1), [.025, .975]).tolist()
        tests[method] = dict(diff=int(diff.sum()), ci=ci, wins=int((diff<0).sum()), ties=int((diff==0).sum()))
    gates = {'pooled/'+m: tests[m]['ci'][1] < 0 for m in METHODS[1:-1]}
    for b in old.BRANCHES[1:4]:
        for m, j in [('counter', 2), ('latest', 0)]:
            gates[b+'/'+m] = bool(get(b,'rnn')[:, j].sum() <= get(b,m)[:, j].sum())
    gates['steady'] = bool(get('keep','rnn')[:, 1].sum() <= get('keep','counter')[:, 1].sum())
    gates['history'] = intervention['changes'] > 0
    gates['core'] = demo['mismatch'] == demo['code_errors'] == 0
    return tests, gates


def main(dest, pilot):
    guard()
    dest.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    learned, training = fit()
    intervention = interventions(learned)
    seeds = [217999] if pilot else list(range(218000, 218128))
    ws = old.worlds(seeds)
    init = np.array([w['initial'] for w in ws])
    cut = np.array([w['cut'] for w in ws])
    scores, changes = {}, {}
    with (dest/'events.jsonl.gz').open('xb') as stream, gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as f:
        for w in ws:
            f.write(encode(w)+b'\n')
        for mode in ('alternate', 'random'):
            for branch in old.BRANCHES:
                guard()
                q, k, m, y, labels = old.ledger(ws, mode, [branch]*len(ws))
                code, states = evaluate(labels, learned)
                if branch == 'keep':
                    steady, baseline, order = y, states, q
                assert np.array_equal(q, order)
                for stop in range(24):
                    altered = labels[1].copy()
                    altered[:, stop:] ^= 1
                    # All learned decisions depend only on these codes and fixed weights.
                    check = histories(labels[0], altered)
                    assert np.array_equal(check[:, :stop+3], code[:, :stop+3])
                prefix = mode+'/'+branch
                preds = {}
                for method, state in states.items():
                    key = prefix+'/'+method
                    detail, pred, visible = old.score(init, y, steady, m, k, q, state, cut,
                                                      'counter' if method == 'counter' else 'bayes')
                    assert np.array_equal(state[~visible], baseline[method][~visible])
                    scores[key] = detail.tolist()
                    preds[method] = pred
                diff = preds['rnn'] != preds['masked']
                changes[prefix] = [int((diff & (preds['rnn'] == y)).sum()), int((diff & (preds['rnn'] != y)).sum())]
                if prefix == 'alternate/both':
                    demo = live(seeds[0], k[0], m[0], q[0], labels[1][0], learned, code[0], preds['rnn'][0])
                    old.write(dest/'core.json', demo)
                for i, s in enumerate(seeds):
                    f.write(encode([prefix, s, q[i].tolist(), labels[1][i,:21].tolist(), code[i].tolist(),
                                    {name: [states[name][i].tolist(), preds[name][i].tolist()] for name in METHODS}])+b'\n')
    totals = {k: np.sum(v, axis=0).tolist() for k, v in scores.items()}
    tests, gates = criteria(scores, len(seeds), demo, intervention)
    prev = old.prev
    files = [HERE/p for p in ('PLAN.md','study1170.py','audit.py')] + [Path(old.__file__), Path(prev.__file__),
             Path(prev.base.__file__), HERE.parent/'active_1167/policy.py', prev.base.PREV,
             prev.base.twins.prev.HERE/'run.py', prev.base.twins.old.HERE/'run.py']
    files.extend(p for p in prev.base.twins.old.CORE.glob('*.py') if p.name != 'stage.py')
    old.write(dest/'report.json', dict(seeds=seeds, fit=learned, columns=old.COLUMNS, scores=scores,
              totals=totals, tests=tests, gates=gates, intervention=intervention, changes=changes,
              passed=all(gates.values()) if not pilot else None, train_seconds=training, seconds=time.perf_counter()-start,
              python=sys.version.split()[0], numpy=np.__version__,
              sources={p.relative_to(ROOT).as_posix(): prev.base.twins.prev.sha(p) for p in files}))
    print('checked', len(seeds), 'worlds', 'core', demo['mismatch'], demo['code_errors'], 'history', intervention['changes'])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser()
    cli.add_argument('dest', type=Path)
    cli.add_argument('--pilot', action='store_true')
    args = cli.parse_args()
    main(args.dest, args.pilot)
