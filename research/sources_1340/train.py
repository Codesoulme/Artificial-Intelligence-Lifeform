"""Moment learning for signed histories with anonymous, revisable sources."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reversals_1339.train import read,save,digest,SEEDS,fingerprint
MAIN='local'
CASES=('steady','change','remove')
ARMS=(MAIN,'one','pooled','separate','known','privileged')


def train():
    return dict(seed=761340,count=96)


def learn(seed):
    rng=np.random.default_rng(seed)
    initial=rng.integers(2,size=4096)
    flips=rng.random((23,4096))<.04
    active=np.vstack([initial,flips]).cumsum(0)%2
    feedback=rng.random(active.shape)<np.where(active,.90,.20)
    mu=feedback.mean()
    x=feedback-mu
    c1=(x[:-1]*x[1:]).mean()
    c2=(x[:-2]*x[2:]).mean()
    decay=c2/c1
    gap=np.sqrt(c1/decay)
    assert 0<mu-gap<mu+gap<1 and 0<decay<1
    return [float(mu+gap),float(mu-gap),float((1-decay)/2)]


def tasks(fit):
    rng=np.random.default_rng(fit['seed'])
    w=fit['count']
    ranks=np.stack([rng.permutation(12) for _ in range(w)])
    chosen=rng.integers(12,size=w)
    sources=np.array([[rng.permutation(12) for _ in range(w)] for _ in range(24)])
    y=rng.integers(6,size=(24,w,4))
    coin=rng.random(sources.shape)
    bump=rng.integers(1,6,size=sources.shape)
    late=np.arange(24)[:,None,None]>=12
    switch=ranks%6<2
    for case in CASES:
        reliable=(ranks<6)^(late & switch & (case!='steady'))
        q=np.where(reliable,.90,.20)
        rates=np.take_along_axis(q,sources,axis=2)
        truth=np.repeat(y,3,axis=2)
        values=(truth+(coin>=rates)*bump)%6
        absent=late & (sources==chosen[None,:,None]) & (case=='remove')
        feedback=np.where(absent,-1,(values==truth).astype(int))
        obs=np.take_along_axis(feedback,sources.argsort(axis=2),axis=2)
        changed=np.take_along_axis(np.broadcast_to(switch,sources.shape),sources,axis=2)
        yield case,dict(source=sources,values=np.where(absent,-1,values),obs=obs,
                        y=y,q=q,affected=changed.reshape(24,w,4,3).any(3),
                        withdrawn=(sources==chosen[None,:,None]).reshape(24,w,4,3).any(3))


def advance(obs,theta,state=None):
    shape=obs.shape[1:]
    if state is None:
        state=dict(local=np.full(shape,.5),known=np.full(shape,.5),
                   wins=np.zeros(shape),total=np.zeros(shape))
    z={k:np.array(v) for k,v in state.items()}
    curves={m:[] for m in ('local','known','pooled','separate')}
    for item in obs:
        for m,(hi,lo,rate) in [('local',theta),('known',(.9,.2,.04))]:
            p=z[m]
            curves[m].append(lo+p*(hi-lo))
            a=p*np.where(item>0,hi,1-hi)
            b=(1-p)*np.where(item>0,lo,1-lo)
            z[m]=np.where(item>=0,rate+(1-2*rate)*a/(a+b),p)
        a,b=z['wins'],z['total']
        curves['separate'].append((1+a)/(2+b))
        mean=(1+a.sum(1,keepdims=True))/(2+b.sum(1,keepdims=True))
        curves['pooled'].append(np.broadcast_to(mean,shape))
        z['wins']=a+(item==1)
        z['total']=b+(item>=0)
    return {m:np.array(v) for m,v in curves.items()},{m:v.tolist() for m,v in z.items()}


def answer(values,p,one=False):
    x=values.reshape(*values.shape[:2],4,3)
    v=p.reshape(x.shape)
    keep=x>=0
    if one:
        best=np.where(keep,v,-1).argmax(-1)
        keep=keep & (np.arange(3)==best[...,None])
    lik=np.where(x[...,None]==np.arange(6),v[...,None],(1-v[...,None])/5)
    weights=np.where(keep[...,None],lik,1.).prod(-2)
    prob=weights/weights.sum(-1,keepdims=True)
    top=np.rint(prob.max(-1)*1e7).astype(int)
    acts=np.where(top>=7500000,prob.argmax(-1),-1)
    return np.stack([acts,top],axis=-1)


def infer(data,curves):
    out={}
    for m in ARMS:
        q=data['q'] if m=='privileged' else curves['local' if m=='one' else m]
        prob=np.take_along_axis(q,data['source'],axis=2)
        out[m]=answer(data['values'],prob,m=='one')
    return out


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked evaluation archives',len(result))
