"""T1186. Learn separate effects of prediction error on retention and peer feedback."""
import argparse, hashlib, math, os, sys, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = HERE.parent/'suspension_1185'
sys.path.append(str(PREV))
import run1185 as old
from run1185 import encode, digest, dump, load, choose, sample
import numpy as np

ARMS = ('stable', 'swap', 'partial', 'return', 'flat')
TRAIN = ('full', 'memory', 'signal', 'joint', 'time', 'local')
MODELS = TRAIN + ('exp', 'count')
CUTS = ('noG', 'noK', 'noGK', 'expected')
POLICIES = tuple(x+'_'+s for x in MODELS for s in ('choose','fixed','replay')) + tuple(
    x+'_replay' for x in CUTS+('pause','keep'))
STAGES = ('fit','test','life','resume','audit')


def guard(folder):
    old.guard(folder)
    if any((p/'STOP').exists() for p in (HERE, HERE.parent/'occupancy_1184')):
        raise SystemExit('STOP')


def scene(seed, arm):
    if arm=='return':
        rows=old.scene(seed,'stable')
        rows[8:11]=old.scene(seed,'swap')[8:11]
        return rows
    return old.scene(seed,arm)


def mask(model):
    return np.array([1,1,1,model!='local',model not in ('local','time'),model!='local',1,1,
                     model in ('full','memory'),model in ('full','signal')], dtype=float)


def gradient(params, data, model):
    n,T,_=data.shape
    ix=np.arange(n)
    active=mask(model)
    w=params*active
    h=np.zeros((n,4))
    tape=[]
    loss=0.
    for s,y in data.transpose(1,2,0):
        z=w[6]*h[ix,s]+w[7]
        loss+=np.logaddexp(0,(1-2*y)*z).sum()
        p=1/(1+np.exp(-z))
        err=p-y
        q=(err**2-.25)[:,None]
        m=s[:,None]==np.arange(4)
        x=(2*y-1)[:,None]
        a=np.tanh(w[0]*h+w[1]*x+w[2])
        b=np.tanh((w[3]+w[8]*q)*h+(w[4]+w[9]*q)*x+w[5]) if model!='local' else h
        nxt=np.where(m,a,b)
        tape.append((h,nxt,m,x,s,err,q,p))
        h=nxt
    g=np.zeros(10)
    dh=np.zeros_like(h)
    for prev,nxt,m,x,s,err,q,p in reversed(tape):
        u=dh*(1-nxt*nxt)
        a=u*m
        b=u-a
        g[:3]+=[(a*prev).sum(),(a*x).sum(),a.sum()]
        if model!='local':
            g[3:6]+=[(b*prev).sum(),(b*x).sum(),b.sum()]
            g[8:]+=[(b*q*prev).sum(),(b*q*x).sum()]
            dq=(b*(w[8]*prev+w[9]*x)).sum(1)
            dz=err+dq*2*err*p*(1-p)
            dh=w[0]*a+(w[3]+w[8]*q)*b
        else:
            dz=err
            dh=w[0]*a+dh*(~m)
        g[6]+=dz@prev[ix,s]
        g[7]+=dz.sum()
        dh[ix,s]+=dz*w[6]
    return loss/(n*T),g*active/(n*T)


def fit(out,pilot):
    scenes=[scene(i,'train') for i in range(246000,246000+(32 if pilot else 512))]
    rows=[sample(x) for x in scenes]
    assert rows==[sample(x,True) for x in scenes]
    data=np.array(rows)
    result=dict(observations=rows,models={},pilot=pilot)
    prior=load(PREV/'results/fit.json.gz')
    assert rows==prior['observations'][:len(rows)]
    for model in TRAIN:
        w=np.array([.8,.3,0.,.9,0.,0.,1.,0.,0.,0.])
        m=np.zeros(10)
        v=m.copy()
        losses=[]
        for t in range(1,102):
            if t%10==1:guard(out)
            loss,g=gradient(w,data,model)
            losses.append(loss)
            if t==101:break
            if t==17:
                subset=data[:16]
                numeric=np.array([(gradient(w+e,subset,model)[0]-gradient(w-e,subset,model)[0])/2e-5
                                  for e in np.eye(10)*1e-5])
                error=float(np.abs(numeric-gradient(w,subset,model)[1]).max())
                assert error<1e-7
            m=.9*m+.1*g
            v=.999*v+.001*g*g
            w-=.05*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        if not pilot and model in ('joint','local'):
            old_model=prior['models'][model]
            np.testing.assert_allclose(old_model['weights'],w[:8],rtol=0,atol=1e-10)
            np.testing.assert_allclose(old_model['loss'],losses,rtol=0,atol=1e-10)
        result['models'][model]=dict(weights=w.tolist(),loss=losses,gradient_error=error)
        print(model,losses[-1],error,w[8:].tolist(),flush=True)
    dump(out/'fit.json.gz',result)


def predict(model,state,pair,weights):
    return old.predict('full' if model in CUTS else model,state,pair,weights)


def update(model,h,s,y,weights):
    if model in ('count','exp','local'):
        return old.update(model,h,s,y,weights)
    w=weights['full' if model in CUTS else model]['weights']
    x=2*y-1
    p=predict(model,h,[s],weights)[0]
    if model=='expected':
        # The peer update sees which source was queried, but has no access to its new answer.
        def peer(value):
            r=p-.5
            center=(w[3]+w[8]*r*r)*value+w[5]-w[9]*r
            swing=w[4]-w[8]*r*value+w[9]*r*r
            return p*math.tanh(center+swing)+(1-p)*math.tanh(center-swing)
        return [math.tanh(w[0]*v+w[1]*x+w[2]) if i==s else peer(v) for i,v in enumerate(h)]
    q=(p-y)**2-.25
    d=w[3]+(0 if model in ('noG','noGK') else w[8]*q)
    e=w[4]+(0 if model in ('noK','noGK') else w[9]*q)
    return [math.tanh(w[0]*v+w[1]*x+w[2]) if i==s else math.tanh(d*v+e*x+w[5])
            for i,v in enumerate(h)]


def episode(rows,policy,weights,selected=None):
    action,schedule=policy.split('_')
    model='full' if action in ('pause','keep') else action
    h=[.5]*4 if model=='exp' else [0.]*(8 if model=='count' else 4)
    trace=[]
    for t,(pair,tie,truth) in enumerate(rows):
        p=predict(model,h,pair,weights)
        j=selected[t] if schedule=='replay' else tie if schedule=='fixed' else choose(p,tie)
        pause=action=='pause' or (action!='keep' and p[1-j]>.25)
        y=truth[j]
        h=update(model,h,pair[j],y,weights)
        trace.append([j,int(pause),y,*p])
    return trace


def test(out,pilot):
    fitlog=load(out/'fit.json.gz')
    assert fitlog['pilot']==pilot
    log={}
    for seed in ([248999] if pilot else range(249000,249128)):
        guard(out)
        log[seed]={}
        for arm in ARMS:
            rows=scene(seed,arm)
            traces={}
            selected=None
            for policy in POLICIES:
                traces[policy]=episode(rows,policy,fitlog['models'],selected)
                if policy=='full_choose':selected=[x[0] for x in traces[policy]]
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
        individual.run_stage(out,248999 if pilot else 249000,stage)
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
