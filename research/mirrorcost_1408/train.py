"""Freeze the key bank and choose update hyperparameters before any evaluation."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from learnupdate_1395.train import worlds

MAIN = 'agree'
MODES = (MAIN,'local','strict','accumulate','always')
ARMS = ('local','accumulate')
BRANCHES = ('change','mislead','static')


def train():
    src = ROOT.parent/'pairedchange_1407/results'
    assert digest(src/'fit.json')==read(src/'records.json')['fit.json']
    data = read(src/'fit.json')['bank']
    return dict(rate=.7,floor=.05,hazard=.02,threshold=.8,strict=.95,
                bank={s:v['shallow'] for s,v in data.items()})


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


def prob(v):
    a = np.exp(v-v.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)


def labels(seed,branch):
    _,_,cases,base,_,target = streams(seed,branch)
    focus = (base!=target).any(-1)
    gold = np.stack([case[4] for case in cases],axis=-1).reshape(16,384).T
    mask = np.broadcast_to(focus[None],(96,16,4)).transpose(0,2,1).reshape(384,16)
    return gold,mask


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
