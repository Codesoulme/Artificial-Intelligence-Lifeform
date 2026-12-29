"""Produce address lessons from scalar feedback. Hold out the real layout from the writer."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from learnupdate_1395.train import worlds,update,items

MAIN = 'shape'
MODES = (MAIN,'native','delta','shift')
ORDER = (0,1,0)


def train():
    source = ROOT.parent/'answerstop_1398/results'
    assert digest(source/'fit.json')==read(source/'records.json')['fit.json']
    theta = np.array(read(source/'fit.json')['theta'])
    targets = {}
    for seed in SEEDS:
        records = []
        for side,k in [(0,4),(1,12),(0,12)]:
            _,x,l,r,_,y = worlds(23000000+seed+100*side,4)
            p = update(items(x[:,:k],l[:,:k],r[:,:k],y[:,:k]),theta)
            records.append(p.argmax(-1).reshape(16,8).tolist())
        targets[str(seed)] = records
    return dict(theta=theta.tolist(),targets=targets)


def task(seed,side):
    rng = np.random.default_rng(23050000+seed+100*side)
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


def decode(before,after,amplitude):
    base = before.argmax(2)
    diff = after-before
    centered = (diff-diff.mean(2,keepdims=True))/amplitude
    choice = centered.argmax(2)
    error = abs(centered-(np.eye(4)[choice]-.25)).max(2)
    present = error<=.1
    shape = np.where(present,choice,base)
    delta = np.where((diff==0).all(2),base,choice)
    shifted = np.roll(shape,1,axis=0)
    return dict(shape=shape.tolist(),native=after.argmax(2).tolist(),delta=delta.tolist(),
                shift=shifted.tolist(),present=present.tolist(),error=error.tolist())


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
