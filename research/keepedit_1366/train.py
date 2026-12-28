"""Generate fresh two-edit histories and a third protected intervention."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
MAIN='replay'
ARMS=('noop','local','subtract','restore',MAIN,'full')


def train():
    cfg={}
    for s,u in zip(SEEDS,(3761660,4761660)):
        rng=np.random.default_rng(u)
        people=[]
        for _ in range(8):
            first=rng.integers(4,size=6)
            pos=rng.choice(6,3,replace=False)
            new=(first[pos]+rng.integers(1,4,size=3))%4
            people.append(dict(first=first.tolist(),pos=pos.tolist(),new=new.tolist(),
                               extra=rng.integers(4,size=2).tolist()))
        cfg[str(s)]=people
    return cfg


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
