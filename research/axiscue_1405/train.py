"""Generate independent teaching streams and fixed schedules for episodic learning."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from learnupdate_1395.train import worlds,update,items

MAIN = 'joint'
MODES = (MAIN,'scale','axis','plain','random','shallow','shift')
ORDER = (0,1,0)


def train():
    source = ROOT.parent/'answerstop_1398/results'
    assert digest(source/'fit.json')==read(source/'records.json')['fit.json']
    theta = np.array(read(source/'fit.json')['theta'])
    targets = {}
    for seed in SEEDS:
        records = []
        for side,k in [(0,4),(1,12),(0,12)]:
            _,x,l,r,_,y = worlds(25000000+seed+100*side,4)
            p = update(items(x[:,:k],l[:,:k],r[:,:k],y[:,:k]),theta)
            records.append(p.argmax(-1).reshape(16,8).tolist())
        targets[str(seed)] = records
    return dict(theta=theta.tolist(),targets=targets,axis_weight=.25,steps=240,batch=16,lr=.002,
                cuts=[8,16,24,28,32],threshold=.5)


def task(seed,side):
    rng = np.random.default_rng(25050000+seed+100*side)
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


def split():
    triples = [[a,b,c] for a in range(16,20) for b in range(24,28) for c in (34,35)]
    return np.array(sorted(triples,key=lambda triple:sum(triple)%2))


def episodes(seed,fit):
    rng = np.random.default_rng(25100000+seed)
    order = np.stack([rng.permutation(16) for _ in range(16)])
    seq = []
    for i,side in enumerate(ORDER):
        labels = np.asarray(fit['targets'][str(seed)][i])
        for j in range(8):
            seq.append((order[:,side*8+j],labels[:,j]))
    for j in (0,3,10,13):
        seq.append((order[:,j],np.full(16,4)))
    for j in (13,10,3,0):
        seq.append((order[:,j],np.asarray(fit['targets'][str(seed)][2-j//8])[:,j%8]))
    return order,seq


def target_rows(seed,fit):
    order,seq = episodes(seed,fit)
    labels = np.full((16,32),4)
    for i,(position,values) in enumerate(seq,1):
        labels[np.arange(16),position] = values
        if i in fit['cuts']:
            yield labels.copy()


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
