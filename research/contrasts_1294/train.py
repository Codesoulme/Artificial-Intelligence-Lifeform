"""Lock observable objects without answers or hidden world numbers."""
from pathlib import Path
import sys
import time
from itertools import product,combinations
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from crossover_1292.train import SEEDS,read,save,digest

MAIN='live'
WORLD=((1,1),(1,0),(0,1),(0,0))
PAIRS=tuple(combinations(range(4),2))


def render(domain,flags,n):
    a,b=flags
    if domain==0:
        grid=[[0]*4 for _ in range(4)]
        line,offset=divmod(n,3)
        for i in (offset,offset+1):
            x,y=(line,i) if a else (i,line)
            grid[x][y]=1 if b else 2+n%3
        return grid
    t=n*5
    return [t,t-3,t+(4 if b else -1),t-2,t+(2 if a else -2)]


def sense(domain,r):
    if domain==0:
        dots=[(i,v) for i,line in enumerate(r) for v in line if v]
        return (int(dots[0][0]==dots[1][0]),int(dots[0][1]==1))
    return (int(r[-1]>r[0]),int(max(r[1:-1])>max(r[0],r[-1])))


def votes(domain,obj):
    x=sense(domain,obj)
    return [int(all(h<=v for h,v in zip(w,x))) for w in WORLD]


def remaining(domain,case,history):
    return [k for k in range(4) if all(votes(domain,case['pool'][i])[k]==b for i,b in history)]


def ask(domain,case,history):
    left=remaining(domain,case,history)
    def gain(i):
        v=votes(domain,case['pool'][i])
        a=sum(v[k] for k in left)
        return min(a,len(left)-a)
    i=max(range(4),key=gain)
    return i if gain(i) else None


def decide(domain,case,history,row):
    v=votes(domain,row)
    choices={v[k] for k in remaining(domain,case,history)}
    return choices.pop() if len(choices)==1 else None


def train():
    out=[]
    for d,blind in product(range(2),repeat=2):
        shape=[(1,1),(0,1),(1,0),(0,0)] if not blind else [(1,1),(0,1)]*2
        out.append(dict(support=render(d,(1,1),0),
                        pool=[render(d,x,i+1) for i,x in enumerate(shape)],
                        test=[render(d,WORLD[(i*3+1)%4],5+i//4) for i in range(12)]))
    return out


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
