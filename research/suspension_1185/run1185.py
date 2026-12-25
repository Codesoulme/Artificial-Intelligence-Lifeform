"""Learn which withdrawal notices to check and when to suspend a prior answer."""
import argparse, gzip, hashlib, json, math, os, random, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np

ARMS = ('stable','swap','partial','flat')
MODELS = ('joint','local','count','exp')
POLICIES = tuple(x+'_'+s for x in MODELS for s in ('choose','fixed')) + ('keep_fixed','pause_fixed','keep_joint','pause_joint')
STAGES = ('fit','test','life','resume','audit')


def guard(folder):
    if any((d/'STOP').exists() for d in (HERE, ROOT, HERE.parent, folder)):
        raise SystemExit('STOP')


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(',',':'), allow_nan=False).encode()


def digest(x):
    return hashlib.sha256(encode(x)).hexdigest()


def dump(path, x):
    raw = encode(x)+b'\n'
    with path.open('xb') as f:
        f.write(gzip.compress(raw, mtime=0) if path.suffix=='.gz' else raw)


def load(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)


def scene(seed, arm):
    rng = random.Random(seed)
    order = rng.sample(range(4),4)
    switch = rng.randint(5,11)
    start = switch if arm=='train' and seed%2 else 8 if arm in ('swap','partial') else 16
    rows=[]
    for t in range(16):
        high = order[:2] if t<start else [order[0],order[2]] if arm=='partial' else order[2:]
        pair = rng.sample(range(4),2)
        tie = rng.randrange(2)
        truth = [int(rng.random() < (.25 if arm=='flat' else .9 if s in high else .05)) for s in pair]
        rows.append([pair,tie,truth])
    return rows


def sample(rows, invert=False):
    # Only random inspections are visible in training.
    out=[]
    for pair,j,labels in rows:
        y=labels.copy()
        if invert:
            y[1-j] ^= 1
        out.append([pair[j],y[j]])
    return out


def gradient(w, data, joint):
    n,T,_=data.shape
    ix=np.arange(n)
    h=np.zeros((n,4))
    tape=[]
    loss=0.
    for s,y in data.transpose(1,2,0):
        z=w[6]*h[ix,s]+w[7]
        loss+=np.logaddexp(0,(1-2*y)*z).sum()
        m=s[:,None]==np.arange(4)
        x=(2*y-1)[:,None]
        a=np.tanh(w[0]*h+w[1]*x+w[2])
        b=np.tanh(w[3]*h+w[4]*x+w[5]) if joint else h
        nxt=np.where(m,a,b)
        tape.append((h,nxt,m,x,s,1/(1+np.exp(-z))-y))
        h=nxt
    g=np.zeros(8)
    dh=np.zeros_like(h)
    for prev,nxt,m,x,s,dz in reversed(tape):
        g[6]+=dz@prev[ix,s]
        g[7]+=dz.sum()
        u=dh*(1-nxt*nxt)
        a=u*m
        b=u-a
        g[:3] += [(a*prev).sum(),(a*x).sum(),a.sum()]
        if joint:
            g[3:6] += [(b*prev).sum(),(b*x).sum(),b.sum()]
        dh=w[0]*a+(w[3]*b if joint else dh*(~m))
        dh[ix,s]+=dz*w[6]
    return loss/(n*T),g/(n*T)


def fit(out,pilot):
    scenes=[scene(i,'train') for i in range(246000,246000+(32 if pilot else 512))]
    rows=[sample(x) for x in scenes]
    assert rows==[sample(x,True) for x in scenes]
    data=np.array(rows)
    result=dict(observations=rows,models={},pilot=pilot)
    for model in ('joint','local'):
        joint=model=='joint'
        w=np.array([.8,.3,0.,.9,0.,0.,1.,0.])
        m=np.zeros(8)
        v=m.copy()
        losses=[]
        for t in range(1,102):
            if t%10==1:
                guard(out)
            loss,g=gradient(w,data,joint)
            losses.append(loss)
            if t==101:
                break
            if t==17:
                subset=data[:16]
                numeric=np.array([(gradient(w+e,subset,joint)[0]-gradient(w-e,subset,joint)[0])/2e-5
                                  for e in np.eye(8)*1e-5])
                error=float(np.abs(numeric-gradient(w,subset,joint)[1]).max())
                assert error<1e-7
            m=.9*m+.1*g
            v=.999*v+.001*g*g
            w-=.05*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        result['models'][model]=dict(weights=w.tolist(),loss=losses,gradient_error=error)
        print(model,losses[0],losses[-1],error,w.tolist(),flush=True)
    dump(out/'fit.json.gz',result)


def predict(model,state,pair,weights):
    if model=='count':
        return [(1+state[s])/(2+state[4+s]) for s in pair]
    if model=='exp':
        return [state[s] for s in pair]
    w=weights[model]['weights']
    return [1/(1+math.exp(-(w[6]*state[s]+w[7]))) for s in pair]


def update(model,h,s,y,weights):
    h=h.copy()
    if model=='count':
        h[s]+=y
        h[s+4]+=1
    elif model=='exp':
        h[s]=.5*h[s]+.5*y
    else:
        w=weights[model]['weights']
        for i,value in enumerate(h):
            if i==s or model=='joint':
                u=0 if i==s else 3
                h[i]=math.tanh(w[u]*value+w[u+1]*(2*y-1)+w[u+2])
    return h


def choose(p,tie):
    a,b=[min(v,.25) for v in p]
    return tie if a==b else int(b>a)


def episode(rows,policy,weights):
    action,schedule=policy.split('_')
    model=action if action in MODELS else 'joint'
    h=[.5]*4 if model=='exp' else [0.]*(8 if model=='count' else 4)
    trace=[]
    for pair,tie,truth in rows:
        p=predict(model,h,pair,weights)
        j=tie if schedule=='fixed' else choose(p,tie)
        pause=action=='pause' or (action!='keep' and p[1-j]>.25)
        y=truth[j]
        h=update(model,h,pair[j],y,weights)
        trace.append([j,int(pause),y,*p])
    return trace


def test(out,pilot):
    fitlog=load(out/'fit.json.gz')
    assert fitlog['pilot']==pilot
    log={}
    for seed in ([246999] if pilot else range(247000,247128)):
        guard(out)
        log[seed]={}
        for arm in ARMS:
            rows=scene(seed,arm)
            traces={p:episode(rows,p,fitlog['models']) for p in POLICIES}
            log[seed][arm]=dict(rows=rows,traces=traces)
    dump(out/'events.json.gz',log)
    print('tested',len(log),len(ARMS),len(POLICIES),flush=True)


def run(out,pilot,stage):
    guard(out)
    out.mkdir(parents=True,exist_ok=True)
    if stage=='fit':fit(out,pilot)
    elif stage=='test':test(out,pilot)
    elif stage in ('life','resume'):
        import individual
        individual.run_stage(out,246999 if pilot else 247000,stage)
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
