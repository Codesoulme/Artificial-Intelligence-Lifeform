"""Freeze the key bank and choose update hyperparameters before any evaluation."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from learnupdate_1395.train import worlds,update,items

MAIN = 'shallow'
ARMS = (MAIN,'joint','exact','shuffle','random')
MODES = ARMS+('blank','batch')
CUTS = (4,12,24)


def bank(seed):
    folder = ROOT.parent/'axiscue_1405/results'
    path = folder/f'{seed}.json.gz'
    assert digest(path)==read(folder/'records.json')[path.name]
    raw = read(path)
    return {k:np.asarray(raw['variants'][k]['keys']) for k in ('shallow','joint','random')}


def train():
    source = ROOT.parent/'answerstop_1398/results'
    assert digest(source/'fit.json')==read(source/'records.json')['fit.json']
    return dict(theta=read(source/'fit.json')['theta'],rate=.7,floor=.05,
                bank={str(seed):{k:v.tolist() for k,v in bank(seed).items()} for seed in SEEDS})


def streams(seed):
    rng = np.random.default_rng(26100000+seed)
    order = np.stack([rng.permutation(32) for _ in range(16)]).reshape(16,4,8)
    cases = [worlds(26000000+seed+100*j,4) for j in range(4)]
    return order,cases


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
    rng = np.random.default_rng(26050000+seed+100*side)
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
