"""Separate the choice of inspection from the action on the other notice."""
import argparse, math, random, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = HERE.parent / 'dual_1187'
sys.path.append(str(PREV))
import run1187 as old
from run1187 import encode, digest, dump, load, choose, scene, ARMS, STAGES
import numpy as np

SIZES = {'direct': 34, 'matched': 34, 'short': 13, 'plain': 7}
METHODS = tuple(SIZES) + ('dual', 'constant', 'full', 'slow', 'hard', 'pause', 'keep')
SCHEDULES = ('choose', 'fixed')


def guard(out):
    old.guard(out)
    if (HERE / 'STOP').exists():
        raise SystemExit('STOP')


def initial():
    return [0.] * 15 + [[]]


def update(h, s, y, models):
    return old.update('dual', h[:15], s, y, models) + [(h[15]+[[s,y]])[-6:]]


def features(h, s, models):
    fast, slow, _ = old.features(h[:15], s, models)
    f, b = 2*fast-1, 2*slow-1
    x = [1., f, b, abs(f), abs(b), abs(f-b), h[8+s]/(2+h[8+s])]
    x += h[12:15] + [(f-b)*d for d in h[12:15]]
    for width in (2,4,6):
        count, vote = [0]*4, [0]*4
        for i, y in h[15][-width:]:
            count[i] += 1
            vote[i] += 2*y-1
        new = [vote[i]/(1+count[i]) for i in range(4)]
        past = [(2*h[4+i]-h[8+i]-vote[i])/(1+h[8+i]-count[i]) for i in range(4)]
        peer = [i for i in range(4) if i != s]
        agreement = sum(new[i]*past[i] for i in peer)
        x += [new[s], past[s], sum(new[i] for i in peer), sum(past[i] for i in peer),
              agreement*new[s], agreement*past[s], agreement*f]
    assert len(x) == SIZES['direct']
    return x


def observations(seed, models, flip=False):
    # The public tie and the probe are separate independent draws.
    random_probe = random.Random(seed+8000000)
    h, records = initial(), []
    for pair, tie, truth in scene(seed, 'train'):
        preferred = choose(old.predict('dual', h[:15], pair, models), tie)
        probe = random_probe.randrange(2)
        if flip:
            truth[1-probe] ^= 1
        y = truth[probe]
        records.append([pair, tie, probe, y, int(probe != preferred)])
        h = update(h, pair[probe], y, models)
    return records


def design(records, models):
    data = []
    for trajectory in records:
        h = initial()
        for pair, tie, j, y, matched in trajectory:
            s = pair[j]
            data.append([y, matched, *features(h,s,models)])
            h = update(h,s,y,models)
    return np.array(data)


def objective(w, data, matched, hessian=False):
    x = data[:,2:2+len(w)]
    y = data[:,0]
    weight = (.25+.5*y)*(2*data[:,1] if matched else 1)/len(y)
    z = x@w
    p = 1/(1+np.exp(-z))
    loss = float(weight@np.logaddexp(0, (1-2*y)*z) + .00005*(w@w))
    g = x.T@(weight*(p-y)) + .0001*w
    if hessian:
        d = weight*p*(1-p)
        return loss, g, x.T@(d[:,None]*x)+.0001*np.eye(len(w))
    return loss, g


def fit(out, pilot):
    prior = load(PREV/'results/fit.json.gz')['models']
    models = {m: dict(weights=prior[m]['weights']) for m in ('full','dual','constant')}
    records = []
    for i in range(252000,252000+(48 if pilot else 768)):
        if i%16 == 0:
            guard(out)
        rows = observations(i,models)
        assert rows == observations(i,models,True)
        records.append(rows)
    data = design(records,models)
    for name,n in SIZES.items():
        w, losses = np.zeros(n), []
        matched = name == 'matched'
        for t in range(11):
            guard(out)
            loss,g,H = objective(w,data,matched,True)
            losses.append(loss)
            if t == 1:
                sample = data[:256]
                fd = [(objective(w+e,sample,matched)[0]-objective(w-e,sample,matched)[0])/2e-5
                      for e in np.eye(n)*1e-5]
                error = float(max(abs(fd-objective(w,sample,matched)[1])))
                assert error < 1e-7
            if t < 10:
                w -= np.linalg.solve(H,g)
        assert loss < losses[0] and np.max(abs(g)) < 1e-7
        models[name] = dict(weights=w.tolist(), loss=losses, gradient_error=error)
        print(name,loss,error,flush=True)
    dump(out/'fit.json.gz',dict(pilot=pilot, models=models, observations=records,
                                matched=int(sum(data[:,1]))))


def decision(h, pair, tie, models, schedule='choose', comparison=True):
    p = old.predict('dual', h[:15], pair, models)
    j = choose(p,tie) if schedule == 'choose' else tie
    s = pair[1-j]
    x = features(h,s,models)
    scores = [sum(a*b for a,b in zip(models[m]['weights'], x[:n], strict=True)) for m,n in SIZES.items() if comparison or m == 'direct']
    return j,p,scores


def episode(rows, schedule, models):
    h, trace = initial(), []
    for pair,tie,truth in rows:
        j,p,scores = decision(h,pair,tie,models,schedule)
        s = pair[1-j]
        base = [old.read(m,h[:15],s,models)[0] for m in ('dual','constant','full','slow','hard')]
        actions = [int(z>0) for z in scores]+[int(v>.25) for v in base]+[1,0]
        y = truth[j]
        trace.append([j,y,p,scores,base,actions])
        h = update(h,pair[j],y,models)
    return trace


def test(out, pilot):
    fitlog = load(out/'fit.json.gz')
    assert fitlog['pilot'] == pilot
    log = {}
    for seed in ([252999] if pilot else range(253000,253128)):
        guard(out)
        log[seed] = {}
        for arm in ARMS:
            rows = scene(seed,arm)
            traces = {s:episode(rows,s,fitlog['models']) for s in SCHEDULES}
            log[seed][arm] = dict(rows=rows,traces=traces)
    dump(out/'events.json.gz',log)
    print('tested',len(log),len(ARMS),len(METHODS),flush=True)

def run(out,pilot,stage):
    guard(out)
    out.mkdir(parents=True,exist_ok=True)
    if stage=='fit':fit(out,pilot)
    elif stage=='test':test(out,pilot)
    elif stage in ('life','resume'):
        import individual
        individual.run_stage(out,252999 if pilot else 253000,stage)
    elif stage=='audit':
        import audit
        audit.run(out,pilot)
    else:raise ValueError(stage)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('--stage',choices=STAGES)
    cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args()
    if args.stage:
        run(args.out,args.pilot,args.stage)
    else:
        if args.out.exists():raise FileExistsError(args.out)
        for stage in STAGES:
            subprocess.run([sys.executable,'-B',__file__,str(args.out),'--stage',stage]+
                           (['--pilot'] if args.pilot else []),check=True)
