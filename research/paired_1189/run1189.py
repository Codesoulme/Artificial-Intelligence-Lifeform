"""T1189. Learn the value of waiting from consecutive, singly inspected notices."""
import argparse, math, random, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = HERE.parent/'discrete_1188'
sys.path.append(str(PREV))
import run1188 as prev
from run1188 import encode, digest, dump, load, initial, update, SCHEDULES, STAGES
import numpy as np

ARMS = prev.ARMS + ('independent',)
METHODS = ('select','before','always','shuffle','separate','local','direct','dual','pause','keep')
DEPLOY = ('full','dual','joint')
PRICE = .01
LABELS = np.array([[-1.,-1.,1.],[-1.,1.,-1.],[1.,-1.,-1.],[1.,1.,1.]])


def guard(out):
    prev.guard(out)
    if (HERE/'STOP').exists():
        raise SystemExit('STOP')


def scene(seed,arm):
    if arm!='independent':
        return prev.scene(seed,arm)
    rng = random.Random(seed)
    rng.sample(range(4),4)
    rng.randint(5,11)
    coin = random.Random(seed+9000000)
    high = [coin.randrange(2) for _ in range(4)]
    rows = []
    for _ in range(16):
        pair,tie = rng.sample(range(4),2),rng.randrange(2)
        rows.append([pair,tie,[int(rng.random()<(.9 if high[s] else .05)) for s in pair]])
    return rows


def pair_features(x,y):
    # Products of signed directions are invariant to exchanging the two sources.
    w = [1.,x[1]*y[1],x[2]*y[2],x[1]*y[2]+x[2]*y[1],x[6]+y[6],x[6]*y[6],
         abs(x[1]-y[1]),abs(x[2]-y[2]),*x[7:10]]
    for i in (13,20,27):
        w.extend([x[i]*y[i],x[i+1]*y[i+1],x[i]*y[i+1]+x[i+1]*y[i]])
    return w


def local(x):
    return [x[i] for i in (0,2,4,6,13,14,20,21,27,28)]


def training(log,models):
    pairs = []
    for rows in log:
        h = initial()
        for t,(s,y) in enumerate(rows[:-1]):
            other,v = rows[t+1]
            if other!=s:
                x,z = [prev.features(h,i,models) for i in (s,other)]
                pairs.append((x,z,pair_features(x,z),2*y+v))
            h = update(h,s,y,models)
    return pairs


def design(pairs,name):
    x,y,w,outcome = map(np.asarray,zip(*pairs))
    if name=='local':
        x,y = [np.array([local(v) for v in rows]) for rows in (x,y)]
    if name!='joint':
        w = w[:,:0]
    return (x,y,w),outcome


def objective(theta,data,hessian=False):
    (x,y,w),outcome = data
    n,k = x.shape
    vectors = (x,y,w)
    cols = (slice(0,k),slice(0,k),slice(k,None))
    potential = np.column_stack([a@theta[c] for a,c in zip(vectors,cols)])
    z = potential@LABELS.T
    z -= z.max(1,keepdims=True)
    mass = np.exp(z)
    norm = mass.sum(1)
    loss = float(np.mean(np.log(norm)-z[np.arange(n),outcome])+.0005*(theta@theta))
    p = mass/norm[:,None]
    mu = p@LABELS
    err = (mu-LABELS[outcome])/n
    grad = theta*.001
    for i,X in enumerate(vectors):
        grad[cols[i]] += X.T@err[:,i]
    if not hessian:
        return loss,grad
    H = .001*np.eye(len(theta))
    for i,X in enumerate(vectors):
        for j,Y in enumerate(vectors):
            cov = p@(LABELS[:,i]*LABELS[:,j])-mu[:,i]*mu[:,j]
            H[cols[i],cols[j]] += X.T@(Y*cov[:,None])/n
    return loss,grad,H


def observations(seed,flip=False):
    return prev.old.sample(scene(seed,'train'),flip)


def fit(out,pilot):
    prior = load(PREV/'results/fit.json.gz')['models']
    models = {m:dict(weights=prior[m]['weights']) for m in ('full','dual','direct')}
    log = []
    for seed in range(254001,254001+(48 if pilot else 768)):
        rows = observations(seed)
        assert rows==observations(seed,True)
        log.append(rows)
    pairs = training(log,models)
    for name in ('joint','separate','local'):
        data = design(pairs,name)
        k = data[0][0].shape[1]+data[0][2].shape[1]
        theta = np.zeros(k)
        losses = []
        for t in range(11):
            guard(out)
            loss,g,H = objective(theta,data,True)
            assert np.allclose(H,H.T,atol=1e-12)
            losses.append(loss)
            if t==1:
                sub = design(pairs[:256],name)
                fd = [(objective(theta+e,sub)[0]-objective(theta-e,sub)[0])/2e-5 for e in np.eye(k)*1e-5]
                error = float(max(abs(fd-objective(theta,sub)[1])))
                assert error<1e-7
            if t<10:
                theta -= np.linalg.solve(H,g)
        assert losses[0]>loss and max(abs(g))<1e-7
        models[name] = dict(weights=theta.tolist(),loss=losses,gradient_error=error)
        print(name,k,len(pairs),loss,error,flush=True)
    dump(out/'fit.json.gz',dict(pilot=pilot,models=models,observations=log,pairs=len(pairs)))


def dot(w,x):
    return sum(a*b for a,b in zip(w,x,strict=True))


def plan(h,pair,tie,models,schedule='choose',controls=False):
    p = prev.old.predict('dual',h[:15],pair,models)
    j = prev.choose(p,tie) if schedule=='choose' else tie
    x,z = [prev.features(h,s,models) for s in (pair[j],pair[1-j])]
    w = models['joint']['weights']
    a,b,c = dot(w[:34],x),dot(w[:34],z),dot(w[34:],pair_features(x,z))
    masses = [math.exp(i*a+k*b+i*k*c) for i in (-1,1) for k in (-1,1)]
    total = sum(masses)
    asked = sum(masses[2:])/total
    marginal = (masses[1]+masses[3])/total
    conditional = [masses[i+1]/(masses[i]+masses[i+1]) for i in (0,2)]
    gain = min(.25,marginal)-(1-asked)*min(.25,conditional[0])-asked*min(.25,conditional[1])
    result = dict(pair=pair,j=j,p=p,asked=asked,prior=marginal,conditional=conditional,gain=gain,wait=gain>PRICE)
    if controls:
        result['others'] = [1/(1+math.exp(-2*dot(models[m]['weights'],v)))
                            for m,v in (('separate',z),('local',local(z)))]
        result['direct'] = dot(models['direct']['weights'],z)
    return result


def decide(q,receipt):
    return (q['conditional'][receipt] if q['wait'] else q['prior'])>.25


def episode(rows,schedule,models):
    h,trace = initial(),[]
    for pair,tie,truth in rows:
        q = plan(h,pair,tie,models,schedule,True)
        j = q['j']
        y = truth[j]
        trace.append([q,y])
        h = update(h,pair[j],y,models)
    return trace


def actions(q,y,other):
    now = q['prior']>.25
    after = q['conditional'][y]>.25
    return list(map(int,[decide(q,y),now,after,decide(q,other),*[p>.25 for p in q['others']],
                          q['direct']>0,q['p'][1-q['j']]>.25,True,False]))


def test(out,pilot):
    fitlog = load(out/'fit.json.gz')
    assert fitlog['pilot']==pilot
    seeds = [254999] if pilot else list(range(255000,255128))
    log = {}
    for seed in seeds:
        guard(out)
        log[seed] = {}
        for arm in ARMS:
            rows = scene(seed,arm)
            log[seed][arm] = dict(rows=rows,traces={s:episode(rows,s,fitlog['models']) for s in SCHEDULES})
    for i,seed in enumerate(seeds):
        for arm in ARMS:
            for s in SCHEDULES:
                trace = log[seed][arm]['traces'][s]
                donor = log[seeds[(i+53)%len(seeds)]][arm]['traces'][s]
                for row,other in zip(trace,donor,strict=True):
                    q,y = row
                    row.extend([other[1],actions(q,y,other[1])])
    dump(out/'events.json.gz',log)
    print('tested',len(log),len(ARMS),len(METHODS),flush=True)

def run(out,pilot,stage):
    guard(out)
    out.mkdir(parents=True,exist_ok=True)
    if stage=='fit':fit(out,pilot)
    elif stage=='test':test(out,pilot)
    elif stage in ('life','resume'):
        import individual
        individual.run_stage(out,254999 if pilot else 255000,stage)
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
