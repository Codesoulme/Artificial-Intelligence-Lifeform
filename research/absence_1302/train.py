"""Independent snapshots with controlled evidence changes."""
from pathlib import Path
import sys
import random
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from pooling_1301.train import read,save,digest,SEEDS,fit_model,forward,counts,features,objects,map_to

MAIN='net'
METHODS=(MAIN,'match','top')
PRIOR=ROOT.parent/'pooling_1301/results'


def train():
    rng=random.Random(61302)
    tasks=[]
    for _ in range(32):
        links=rng.sample(range(8),8)
        kinds=[]
        for k in range(1,5):
            codes=[x for x in range(256) if x.bit_count()==k]
            kinds.append(dict(codes=codes,mem=[rng.randrange(2) for x in codes],
                              query=rng.sample(codes,8),order=rng.randrange(2**31)))
        tasks.append(dict(links=links,kinds=kinds))
    return tasks


def snapshot(case,q,mode):
    x=case['query'][q]
    tab=dict(zip(case['codes'],case['mem']))
    y=tab[x]
    others=sorted((v for v in tab if v!=x),key=lambda v:((v^x).bit_count(),v))
    close=others[0]
    if mode==0:
        rows=list(tab.items())
    elif mode==1:
        rows=[(v,tab[v]) for v in [x]+others[:3]]
    elif mode==2:
        rows=[(v,tab[v]) for v in others]
    elif mode==3:
        rows=[(v,1-y) for v in others[:3]]
    elif mode==4:
        tab[close]=1-y
        rows=list(tab.items())+[(close,1-y)]*31
    elif mode==5:
        rows=list(tab.items())+[(x,y)]*7
    else:
        rows=list(tab.items())+[(x,1-y)]*(1 if mode==6 else 7)
    random.Random(case['order']*64+8*q+mode).shuffle(rows)
    return rows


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
