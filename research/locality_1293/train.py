"""Fit a pairwise frame classifier without inspecting any feedback bits."""
from pathlib import Path
import sys
import time
from itertools import product
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from crossover_1292.train import SEEDS,read,save,digest,BITS
from selector_1289.train import examples

MAIN='live'
CELLS=tuple((tuple(1-z for z in bits),bits) for task in range(2) for bits in BITS)
METHODS=(MAIN,'table','cosine','global','flipA','flipB','frozen')
SUPPORT=['◆ab○→','△gx○→[○]↑○']
SYMBOLS=['◆ab→○','◆x○→','△gx○→[○]↑','◆ab○','△y○→[○]↑○','◆○ab→','◆ab○↓','△gx○→↑○',
         '△gx○[○]→↑○','◆xy○→+','◆ab○→○','△gx○→[○]↓○','◆ab○→[○]','△gx○→○↑○','△ab○→[○]↑○',
         '△gx○→[○]↑○→','◆ab→','△gx○→[○]○↑','◆ab○○→','△gx○→[a]↑○','◆ab○←','△gx○←[○]↑○',
         '◆uvw○→','△gx○→[○]↑→','◆a○b→','○◆ab→','△gx○→[○]○','△uvw○→[○]↑○','◆ab○→↓',
         '△gx→[○]↑○','□ab○→','△gx○→○[○]↑']


def alignment(a,b):
    previous=[0]*(len(b)+1)
    for x in a:
        curr=[0]
        for i,y in enumerate(b):
            curr.append(previous[i]+1 if x==y else max(curr[-1],previous[i+1]))
        previous=curr
    return previous[-1]


def grams(a):
    return Counter(a[i:i+n] for n in (1,2,3) for i in range(len(a)-n+1))


def dot(a,b):
    return sum(v*b[k] for k,v in a.items())


def vector(a,b):
    ga,gb=grams(a),grams(b)
    cos=dot(ga,gb)/(dot(ga,ga)*dot(gb,gb))**.5
    lo,hi=sorted([len(a),len(b)])
    lcs=alignment(a,b)
    u,v=a.count('@'),b.count('@')
    return [cos,1.,lo/hi,lcs/lo,lcs/hi,float(a[0]==b[0]),float(a[-1]==b[-1]),
            float(u==v),float(a[:2]==b[:2]),float(a[-2:]==b[-2:]),
            float(a.startswith('@')==b.startswith('@')),float(a.endswith('@')==b.endswith('@')),
            abs(u-v)/max(u,v,1)]


def learn():
    # The generator supplies weak supervision: same frame across different word families.
    rows=[s.replace(k,'@') for s,k,_ in examples()]
    x,y=[],[]
    for i,a in enumerate(rows):
        for j,b in enumerate(rows):
            if i//12==j//12:
                continue
            x.append(vector(a,b))
            y.append(1 if i%12==j%12 else -1)
    x=np.asarray(x)
    y=np.asarray(y)
    weight=np.where(y==1,11.,1.)
    w=np.linalg.solve((x.T*weight)@x+np.eye(x.shape[1]),(x.T*weight)@y)
    def err(c):
        return int(weight[(x[:,0]>=c)!=(y>0)].sum())
    cutoff=min(set(x[:,0]),key=lambda c:(err(c),c))
    return dict(w=w.tolist(),cut=float(cutoff),size=len(y),positive=int((y==1).sum()),
                trainErrors=int(((x@w>0)!=(y>0)).sum()),cosErrors=int(((x[:,0]>=cutoff)!=(y>0)).sum()))


def match(r,asked,model):
    a=r['span'].replace(r['stem'],'@')
    x=np.array([vector(a,s['span'].replace(s['stem'],'@')) for s in asked])
    y=x@np.array(model['w'])
    def pick(z,valid):
        return int(np.argmax(z)) if valid and abs(z[0]-z[1])>1e-10 else None
    return dict(raw=y.tolist(),cos=x[:,0].tolist(),learned=pick(y,max(y)>0),
                simple=pick(x[:,0],max(x[:,0])>=model['cut']))


def train():
    model=learn()
    root=ROOT.parent/'crossover_1292/results'
    assert digest(root/'fit.json')==read(root/'records.json')['fit.json']
    prior=read(root/'fit.json')
    result={'model':model}
    for turn,seed in enumerate(map(str,SEEDS)):
        def item(s):
            return dict(span=s,stem='○',options=[turn,1-turn])
        tasks=[prior[seed],dict(asked=list(map(item,SUPPORT)),rows=list(map(item,SYMBOLS+SUPPORT)))]
        for task in tasks:
            task['pairs']=[match(r,task['asked'],model) for r in task['rows']]
        result[seed]=tasks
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
