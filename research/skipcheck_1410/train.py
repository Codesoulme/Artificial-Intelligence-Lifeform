"""Freeze the key bank and choose update hyperparameters before any evaluation."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from learnupdate_1395.train import worlds

MAIN = 'optional'
MODES = (MAIN,'force','low','first','oracle')
BRANCHES = ('static','change','noise3','noise9','noise15')
ARMS = ('local','accumulate')


def train():
    def fetch(folder):
        src = ROOT.parent/folder/'results'
        assert digest(src/'fit.json')==read(src/'records.json')['fit.json']
        return read(src/'fit.json')
    params = fetch('mirrorcost_1408')
    params['rule'] = fetch('checkcost_1409')
    return params


def streams(seed,branch):
    rng = np.random.default_rng(30100000+seed)
    order = np.stack([rng.permutation(32) for _ in range(16)]).reshape(16,4,8)
    which = rng.permutation(16)%4
    left,right = [np.array([rng.permutation(4)[:2] for _ in range(16)])+d for d in (0,4)]
    cases = [worlds(30000000+seed+100*j,4) for j in range(4)]
    base = np.stack([case[0] for case in cases],1)
    target = base.copy()
    rows = np.arange(16)
    for pair in (left,right):
        target[rows[:,None],which[:,None],pair] = base[rows[:,None],which[:,None],pair[:,::-1]]
    post = target if branch=="change" else base
    after = []
    for j in range(4):
        _,x,l,r,y,bad = worlds(30010000+seed+100*j,4)
        i,t,q = np.indices(y.shape)
        control = x[i,t,q,post[i,j,4+q]]
        fact = np.where(control,r,l)
        corrected = x[i,t,q,post[i,j,fact]]
        observed = (corrected+bad-y)%4
        if branch.startswith('noise'):
            span = int(branch[5:])
            i0,t0,q0 = np.indices(y[:,:span].shape)
            ctrl = x[i0,t0,q0,target[i0,j,4+q0]]
            slot = np.where(ctrl,r[:,:span],l[:,:span])
            observed[:,:span] = (x[i0,t0,q0,target[i0,j,slot]]+bad[:,:span]-y[:,:span])%4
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


def prob(v):
    a = np.exp(v-v.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)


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
