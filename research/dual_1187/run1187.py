"""T1187. Learn to mix a frozen recurrent predictor and a slow source-specific history."""
import argparse, hashlib, math, random, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = HERE.parent/'surprise_1186'
sys.path.append(str(PREV))
import run1186 as fast
from run1186 import encode, digest, dump, load, choose, sample
import numpy as np

ARMS = ('stable','swap','return','partial','flat','long')
SIZES = {'dual':9, 'constant':1, 'static':6}
MODELS = tuple(SIZES)+('full','slow','local','time','hard')
POLICIES = tuple(x+'_'+s for x in MODELS for s in ('choose','fixed','replay'))+('pause_replay','keep_replay')
STAGES = ('fit','test','life','resume','audit')


def guard(folder):
    fast.guard(folder)
    if (HERE/'STOP').exists():raise SystemExit('STOP')


def scene(seed,arm):
    if arm not in ('train','long'):
        return fast.scene(seed,arm)
    rng=random.Random(seed)
    order=rng.sample(range(4),4)
    rng.randint(5,11)
    clock=random.Random(seed+4000000)
    start=clock.randint(4,9)
    length=(0,16,clock.choice([2,4]))[seed%3]
    if arm=='long':start,length=5,5
    rows=[]
    for t in range(16):
        high=order[2:] if start<=t<start+length else order[:2]
        pair=rng.sample(range(4),2)
        tie=rng.randrange(2)
        truth=[int(rng.random()<(.9 if s in high else .05)) for s in pair]
        rows.append([pair,tie,truth])
    return rows


def features(h,s,models):
    f=fast.predict('full',h,[s],models)[0]
    n=h[8+s]
    slow=(h[4+s]+1)/(n+2)
    return f,slow,[1.,f-slow,abs(f-slow),abs(f-.5),abs(slow-.5),n/(n+2),*h[12:]]


def read(model,h,s,models):
    if model in ('local','time'):
        return fast.predict(model,h,[s],models)[0],None
    f,b,x=features(h,s,models)
    if model in SIZES:
        logit=sum(a*v for a,v in zip(models[model]['weights'],x))
        alpha=1/(1+math.exp(-logit))
    elif model=='hard':alpha=float(h[12]>=0)
    else:alpha=float(model=='full')
    return alpha*f+(1-alpha)*b,alpha


def predict(model,h,pair,models):
    return [read(model,h,s,models)[0] for s in pair]


def update(model,h,s,y,models):
    if model in ('local','time'):
        return fast.update(model,h,s,y,models)
    f,b,_=features(h,s,models)
    delta=(b-y)**2-(f-y)**2
    nxt=fast.update('full',h[:4],s,y,models)+h[4:12]
    nxt[4+s]+=y
    nxt[8+s]+=1
    return nxt+[.4*h[12]+.6*delta,.85*h[13]+.15*delta,delta]


def training(rows,models):
    data=[]
    for trajectory in rows:
        h=[0.]*15
        for s,y in trajectory:
            f,b,x=features(h,s,models)
            data.append([f,b,y,*x])
            h=update('dual',h,s,y,models)
    return np.array(data)


def gradient(w,data):
    f,b,y=data[:,:3].T
    x=data[:,3:3+len(w)]
    alpha=1/(1+np.exp(-(x@w)))
    p=alpha*f+(1-alpha)*b
    loss=-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))+.00005*(w@w)
    grad=x.T@((p-y)/(p*(1-p))*(f-b)*alpha*(1-alpha))/len(p)+.0001*w
    return float(loss),grad


def fit(out,pilot):
    prior=load(PREV/'results/fit.json.gz')['models']
    models={m:dict(weights=prior[m]['weights']) for m in ('full','time','local')}
    scenes=[scene(i,'train') for i in range(250000,250000+(48 if pilot else 768))]
    rows=[sample(x) for x in scenes]
    assert rows==[sample(x,True) for x in scenes]
    data=training(rows,models)
    for model,n in SIZES.items():
        w=np.zeros(n);m=w.copy();v=w.copy();losses=[]
        for t in range(1,202):
            if t%20==1:guard(out)
            loss,g=gradient(w,data)
            losses.append(loss)
            if t==201:break
            if t==17:
                numeric=np.array([(gradient(w+e,data)[0]-gradient(w-e,data)[0])/2e-5 for e in np.eye(n)*1e-5])
                error=float(np.max(np.abs(g-numeric)))
                assert error<1e-7
            m=.9*m+.1*g
            v=.999*v+.001*g*g
            w-=.06*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        models[model]=dict(weights=w.tolist(),loss=losses,gradient_error=error)
        print(model,losses[-1],error,w.tolist(),flush=True)
    dump(out/'fit.json.gz',dict(pilot=pilot,models=models,observations=rows))


def episode(rows,policy,models,selected=None):
    action,schedule=policy.split('_')
    model='dual' if action in ('pause','keep') else action
    h=[0.]*(4 if model in ('time','local') else 15)
    trace=[]
    for t,(pair,tie,truth) in enumerate(rows):
        preds=[read(model,h,s,models) for s in pair]
        p=[v[0] for v in preds]
        j=selected[t] if schedule=='replay' else tie if schedule=='fixed' else choose(p,tie)
        pause=action=='pause' or (action!='keep' and p[1-j]>.25)
        y=truth[j]
        h=update(model,h,pair[j],y,models)
        trace.append([j,int(pause),y,*p,preds[1-j][1]])
    return trace


def test(out,pilot):
    fitlog=load(out/'fit.json.gz')
    assert fitlog['pilot']==pilot
    log={}
    for seed in ([250999] if pilot else range(251000,251128)):
        guard(out)
        log[seed]={}
        for arm in ARMS:
            rows=scene(seed,arm)
            traces={}
            selected=None
            for policy in POLICIES:
                traces[policy]=episode(rows,policy,fitlog['models'],selected)
                if policy=='dual_choose':selected=[x[0] for x in traces[policy]]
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
        individual.run_stage(out,250999 if pilot else 251000,stage)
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
