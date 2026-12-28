"""Freeze language decisions and a stream of addressed read-modify-write operations."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from transfer_1287.train import SEEDS,read,save,digest,train as upstream

MAIN='slice'
ARMS=tuple(a+str(k) for k in range(2) for a in ('teach','affected','full',MAIN))
OPS=[(0,'set',1),(1,'set',3),(2,'set',2),(3,'set',0),(4,'set',3),(5,'set',1),
     (2,'set',2),(3,'other',1),(0,'self',2),(5,'other',1),(1,'self',1),(None,'set',0),
     (4,'other',2),(1,'self',1),(3,'other',3)]


def train():
    old=upstream()
    assert old==read(ROOT.parent/'transfer_1287/results/fit.json')
    result={}
    for turn,seed in enumerate(map(str,SEEDS)):
        seq=old[seed]
        stream=[]
        for q,method,v in OPS:
            if q is None:
                slot=None
                base=1^turn
            else:
                r=seq[2+q]
                slot=r['slot']
                base=r['options'][0]
                assert slot in (0,1) and r['options'][1]==1-base
            stream.append(dict(q=q,slot=slot,base=base,method=method,n=(v+turn*(method=='set'))%4))
        result[seed]=dict(phrases=seq[:8],stream=stream,initial=[(2+turn)%4,(3+turn)%4])
    return result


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
