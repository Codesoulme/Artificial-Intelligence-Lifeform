"""Build unordered calibration problems from published response signs."""
from pathlib import Path
import sys
import time
from itertools import permutations
import random
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from address_1297.train import SEEDS,read,save,digest,address,teacher

MAIN='active'
PARENT=ROOT.parent/'address_1297/results'
PERMS=list(permutations(range(4)))
METHODS=('active','none','ideal','naive','swap','bad','one0','one1','one2','one3')


def load(k):
    assert digest(PARENT/k)==read(PARENT/'records.json')[k]
    return read(PARENT/k)


def transform(x,p):
    return sum(((x>>(3-j))&1)<<(3-i) for i,j in enumerate(p))


def train():
    source,target=load('fit.json')
    vocab=sorted(set(map(address,source['bits'])))
    cases=[]
    rng=random.Random(1298)
    for perm in PERMS:
        order=list(range(12))
        rng.shuffle(order)
        query=[transform(address(target['bits'][5+i]),perm) for i in order]
        cases.append(dict(target=sorted(set(query)),query=query,order=order))
    return dict(source=vocab,cases=cases)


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
    print('Locked write decisions',len(result))
