"""Two frozen policy pairs crossed over common environments."""
from pathlib import Path
from itertools import islice
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from questionvalue_1356.train import (read,save,SEEDS,digest,samples,learn,forward,
                  scenes,pool,matrix,policy,teacher,answer)
from reader_1269.train import archive
MAIN='A'
ARMS=('A','B','blindA','blindB','random','rare','exclude','balance')


def train():
    return dict(seeds=list(range(3761570,3761578)),count=24,
                train=archive('questionvalue_1356','fit.json')['train'])


def models():
    nets={}
    for name,seed in zip('AB',SEEDS):
        saved=archive('questionvalue_1356',str(seed)+'.json.gz')['nets']
        nets[name]=list(map(np.array,saved['learn']))
        nets['blind'+name]=list(map(np.array,saved['blind']))
    return nets


def batches(cfg,seed):
    start=4*SEEDS.index(int(seed))
    for u in cfg['seeds'][start:start+4]:
        for size in (3,5):
            yield f'{size}/{u}',size,islice(scenes(u,cfg,size,False),cfg['count'])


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
    print('Locked split',len(result))
