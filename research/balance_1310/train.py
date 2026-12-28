"""Reconstruct the old fourteen-column tasks and add independent synthetic draws."""
from pathlib import Path
from itertools import combinations
import random
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from messages_1305.train import read,save,SEEDS,digest,fit_model,compress,graph,forward

from retraction_1308.train import teacher,universe,prior,recall
from filtering_1309.train import fit_model as recurrent,tree

MAIN='weighted'
METHODS=('plain','unique',MAIN,'exact')
CASES=('clean','swap','flip','double')


def items(w,k):
    return [sum(1<<i for i in c) for c in combinations(range(w),k)]


def train():
    folder=ROOT.parent/'filtering_1309/results'
    assert digest(folder/'fit.json')==read(folder/'records.json')['fit.json']
    tasks=read(folder/'fit.json')
    rng=random.Random(61310)
    for w in (14,):
        pool=items(w,2)
        test=items(w,3)
        seq=[]
        for j in range(16):
            eligible=rng.sample(test,len(test)-len(test)//4)
            codes=pool+eligible
            values=[rng.randrange(2) for _ in codes]
            size=len(eligible)//6
            for ix,k in enumerate(rng.sample(range(len(pool),len(codes)),2*size)):
                values[k]=-1 if ix<size else -2
            visible=rng.sample(range(w),w)
            change=rng.sample(range(w),4)
            questions=rng.sample(pool,len(pool))
            seq.append(dict(visible=visible,change=change,codes=codes,values=values,questions=questions))
        tasks.extend(seq)
    return tasks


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
