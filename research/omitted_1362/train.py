"""Summarize omitted transitions and carry their possible values forward."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from pathrank_1361.train import SEEDS,read,save,digest,archive,pool,episodes,local
from pathjoins_1355.train import sticky
MAIN='separate'
ARMS=('beam','local','single',MAIN,'fixed','random')


def train():
    return dict(sizes=[5,6],source='pathrank_1361')


def meet(a,b):
    if any(x>=0 and y>=0 and x!=y for x,y in zip(a,b)):
        return None
    return tuple(max(x,y) for x,y in zip(a,b))


def hull(items):
    return tuple(col[0] if len(set(col))==1 else -1 for col in zip(*items))


def recover(rows,base,steps,single):
    bound=tuple(v[0] if len(v)==1 else -1 for v in base)
    active=[(-1,)*len(bound)]
    extra=[]
    cost=0
    for row,step in zip(sorted(rows,key=len),steps,strict=True):
        paths=[tuple(a.get(j,-1) for j in range(len(bound))) for a in row]
        def extend(v):
            return [x for p in paths if (x:=meet(v,p)) is not None]
        candidates={w for v in active for w in extend(v)}
        active=list(map(tuple,step['remaining']))
        assert set(active)<=candidates
        cost+=len(extra)*len(paths)
        extra=[hull(out) for v in extra if (out:=extend(v))]
        dropped=candidates-set(active)
        if dropped:
            extra.append(hull(dropped))
        if single and extra:
            extra=[hull(extra)]
    return [m for v in active+extra if (m:=meet(v,bound)) is not None],cost


def decide(regions,seq):
    tables=[[[x] if x>=0 else [0,1] for x in r] for r in regions]
    return [sticky(tables,q) for q in seq]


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
