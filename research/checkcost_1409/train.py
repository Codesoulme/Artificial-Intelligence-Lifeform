"""Fit a risk estimator on a separate stream, then choose online with a one-check budget."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from learnupdate_1395.train import worlds

MAIN = 'risk'
MODES = (MAIN,'uncertain','random','first','oracle')
BRANCHES = ('change','mislead','static')


def streams(seed,branch):
    rng = np.random.default_rng(28100000+seed)
    order = np.stack([rng.permutation(32) for _ in range(16)]).reshape(16,4,8)
    which = rng.permutation(16)%4
    left,right = [np.array([rng.permutation(4)[:2] for _ in range(16)])+d for d in (0,4)]
    cases = [worlds(28000000+seed+100*j,4) for j in range(4)]
    base = np.stack([case[0] for case in cases],1)
    target = base.copy()
    rows = np.arange(16)
    for pair in (left,right):
        target[rows[:,None],which[:,None],pair] = base[rows[:,None],which[:,None],pair[:,::-1]]
    post = target if branch=="change" else base
    after = []
    for j in range(4):
        _,x,l,r,y,bad = worlds(28010000+seed+100*j,4)
        i,t,q = np.indices(y.shape)
        control = x[i,t,q,post[i,j,4+q]]
        fact = np.where(control,r,l)
        corrected = x[i,t,q,post[i,j,fact]]
        observed = (corrected+bad-y)%4
        if branch=='mislead':
            i0,t0,q0 = np.indices(y[:,:6].shape)
            ctrl = x[i0,t0,q0,target[i0,j,4+q0]]
            slot = np.where(ctrl,r[:,:6],l[:,:6])
            observed[:,:6] = (x[i0,t0,q0,target[i0,j,slot]]+bad[:,:6]-y[:,:6])%4
        after.append((None,x,l,r,corrected,observed))
    return order,cases,after,base%4,post%4,target%4


def sequence(order,cases):
    rows = np.arange(16)
    for t in range(24):
        for op in range(4):
            for j,case in enumerate(cases):
                _,x,l,r,_,y = case
                left,right = l[:,t,op],r[:,t,op]
                idx = np.stack([order[rows,j,left],order[rows,j,right],order[:,j,4+op]],1)
                yield idx,x[:,t,op],y[:,t,op]


def inputs(seed,b):
    src = ROOT.parent/'mirrorcost_1408/results'
    path = src/f'{seed}.json.gz'
    assert digest(path)==read(src/'records.json')[path.name]
    logs = read(path)['traces'][b]
    fast,slow = [np.array(logs[k]) for k in ('local','accumulate')]
    order,_,parts,_,_,_ = streams(seed,b)
    feedback = np.stack([v for _,_,v in sequence(order,parts)])
    truth = np.stack([part[4] for part in parts],-1).reshape(16,384).T
    recent = np.zeros((4,16,2))
    history = []
    for i,y in enumerate(feedback):
        j = i%4
        history.append(recent[j].copy())
        shock = np.stack([1-a[i,np.arange(16),y] for a in (fast,slow)],1)
        recent[j] = .75*recent[j]+.25*shock
    return fast,slow,np.asarray(history),truth


def features(fast,slow,history):
    u,v = 1-fast.max(2),1-slow.max(2)
    a,b = history.transpose(2,0,1)
    d = np.abs(fast-slow).sum(2)*.5
    mismatch = (fast.argmax(2)!=slow.argmax(2)).astype(float)
    return np.stack([np.ones_like(u),u,v,d,mismatch,a,b,u*a,u*b,d*a,d*b,mismatch*a,mismatch*b,a*b,u*u,v*v],2)


def blocks(z):
    return z.reshape(24,16,16).transpose(0,2,1).reshape(-1,16)


def loss(fast,y):
    return np.where(fast.max(2)<.8,1,5*(fast.argmax(2)!=y)).astype(float)


def risks(fast,slow,history,w):
    score = features(fast,slow,history)@w
    return blocks(np.where(fast.max(2)<.8,1,np.clip(score,0,5)))


def thresholds(values):
    future = np.zeros(len(values))
    out = np.zeros(16)
    for i in reversed(range(16)):
        out[i] = future.mean()
        future = np.where(values[:,i]>=out[i],values[:,i],future)
    return out.tolist()


def train():
    result = {}
    for seed,other in zip(SEEDS,SEEDS[::-1]):
        samples = [inputs(other,k) for k in BRANCHES]
        x,y = [],[]
        for fast,slow,hist,gold in samples:
            active = fast.max(2)>=.8
            x.append(features(fast,slow,hist)[active])
            y.append(loss(fast,gold)[active])
        x,y = np.vstack(x),np.concatenate(y)
        w = np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)
        score = np.vstack([risks(f,s,h,w) for f,s,h,_ in samples])
        low = np.vstack([blocks(1-f.max(2)) for f,_,_,_ in samples])
        result[str(seed)] = dict(source=other,w=w.tolist(),risk=thresholds(score),uncertain=thresholds(low))
    return result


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
    print('Locked instructions',len(result))
