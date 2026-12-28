"""Learn a pre-observation reliability predictor by backpropagation through time."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from donors_1333.train import read,save,digest,SEEDS,fingerprint,Evidence,memory
MAIN='rnn'
CASES=('steady','once','twice','iid')
CUT=.75


def train():
    return dict(seed=761337,count=48,widths=[6,8])


def tasks(fit):
    rng=np.random.default_rng(fit['seed'])
    for width in fit['widths']:
        for i in range(fit['count']):
            vocab=rng.permutation(1000)[:width]
            free=vocab[rng.integers(width,size=(16,6,3))]
            start=rng.permutation(6)<3
            random=rng.integers(2,size=(16,6)).astype(bool)
            t=np.arange(16)[:,None]
            for case,change in zip(CASES,(t<0,t>=8,(t>=6)&(t<11),None)):
                active=random if change is None else start^change
                a,b,c=free.transpose(2,0,1)
                yield f'{width}/{case}/{i}',a,np.where(active,a,b),np.where(active,a,c),active


def sample(rng):
    rate=rng.choice([0.,.04,.10,.20],size=96)
    active=rng.integers(2,size=96).astype(bool)
    flips=rng.random((11,96))<rate
    flags=np.cumsum(np.vstack([active,flips]),axis=0)%2==1
    a,b,c=rng.integers(6,size=(3,12,96))
    return np.where(flags|(a==b),1.,-1.),(flags|(a==c)).astype(float)


def step(params,h,signal):
    w,u,b,v,d=params
    return np.tanh(h@w+signal[:,None]*u+b)


def forecast(params,h):
    return 1/(1+np.exp(-(h@params[3]+params[4][0])))


def sequence(params,signals,h=None):
    if h is None:
        h=np.zeros((signals.shape[1],8))
    states=[h]
    pred=[]
    for signal in signals:
        pred.append(forecast(params,h))
        h=step(params,h,signal)
        states.append(h)
    return np.array(pred),np.array(states)


def loss_grad(params,x,y):
    w,u,b,v,d=params
    p,h=sequence(params,x)
    loss=-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))
    dw,du,db,dv,dd=[np.zeros_like(q) for q in params]
    diff=(p-y)/y.size
    dh=np.zeros_like(h[0])
    for t in reversed(range(len(x))):
        delta=dh*(1-h[t+1]*h[t+1])
        dw+=h[t].T@delta
        du+=x[t]@delta
        db+=delta.sum(0)
        dv+=h[t].T@diff[t]
        dd[0]+=diff[t].sum()
        dh=delta@w.T+diff[t,:,None]*v
    return float(loss),[dw,du,db,dv,dd]


def fit_model(seed):
    rng=np.random.default_rng(seed)
    params=[rng.normal(0,.18,shape) for shape in ((8,8),8,8,8,1)]
    avg=[0]*5
    sq=[0]*5
    trace=dict(loss=[],gradient=[])
    for i in range(1,481):
        batch=sample(rng)
        loss,grads=loss_grad(params,*batch)
        if i in (1,120,240,480):
            trace['loss'].append(loss)
        if i==1:
            for w,g in zip(params,grads):
                loc=np.unravel_index(abs(g).argmax(),g.shape)
                val=w[loc]
                w[loc]=val+1e-5
                up=loss_grad(params,*batch)[0]
                w[loc]=val-1e-5
                down=loss_grad(params,*batch)[0]
                w[loc]=val
                trace['gradient'].append(float(abs(g[loc]-(up-down)/2e-5)))
            assert max(trace['gradient'])<1e-6
        for j,(w,g) in enumerate(zip(params,grads)):
            avg[j]=.9*avg[j]+.1*g
            sq[j]=.999*sq[j]+.001*g*g
            w-=.015*(avg[j]/(1-.9**i))/(np.sqrt(sq[j]/(1-.999**i))+1e-8)
    return params,trace


def observations(a,b):
    return [((t,g),int(a[t,g]==b[t,g])) for t in range(len(a)) for g in range(6)]


def quantize(p):
    return np.rint(p*1e7).astype(int).tolist()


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
