"""Freeze the key bank and choose update hyperparameters before any evaluation."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from learnupdate_1395.train import worlds

MAIN = 'local'
MODES = (MAIN,'accumulate','global','joint')
CUTS = (24,28,32,36,40,48)


def train():
    src = ROOT.parent/'onlinekeys_1406/results'
    assert digest(src/'fit.json')==read(src/'records.json')['fit.json']
    data = read(src/'fit.json')['bank']
    return dict(rate=.7,floor=.05,hazard=.02,decay=.99,
                bank={s:{k:v[k] for k in ('shallow','joint')} for s,v in data.items()})


def streams(seed,change):
    rng = np.random.default_rng(27100000+seed)
    order = np.stack([rng.permutation(32) for _ in range(16)]).reshape(16,4,8)
    which = rng.permutation(16)%4
    left,right = [np.array([rng.permutation(4)[:2] for _ in range(16)])+d for d in (0,4)]
    cases = [worlds(27000000+seed+100*j,4) for j in range(4)]
    base = np.stack([case[0] for case in cases],1)
    target = base.copy()
    rows = np.arange(16)
    for pair in (left,right):
        target[rows[:,None],which[:,None],pair] = base[rows[:,None],which[:,None],pair[:,::-1]]
    post = target if change else base
    after = []
    for j in range(4):
        _,x,l,r,y,bad = worlds(27010000+seed+100*j,4)
        i,t,q = np.indices(y.shape)
        control = x[i,t,q,post[i,j,4+q]]
        fact = np.where(control,r,l)
        corrected = x[i,t,q,post[i,j,fact]]
        observed = (corrected+bad-y)%4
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


def task(seed,side):
    rng = np.random.default_rng(27050000+seed+100*side)
    x = rng.integers(4,size=(16,32,8))
    x[:,:,4:] %= 2
    extra = x.copy()
    i,j = np.indices((16,32))
    extra[i,j,rng.integers(4,8,size=(16,32))] ^= 1
    op = rng.integers(4,8,size=(16,32,127))
    leaves = rng.integers(4,size=(16,32,128))
    return np.concatenate((x,extra),1),np.tile(op,(1,2,1)),np.tile(leaves,(1,2,1))


def answer(task,table):
    state,ops,leaves = task
    i,j = np.indices(state.shape[:2])
    pos = np.zeros_like(i)
    for _ in range(7):
        bit = state[i,j,4+table[i,ops[i,j,pos]]]
        pos = 2*pos+1+bit
    return state[i,j,table[i,leaves[i,j,pos-127]]]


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
