"""Prepare a fixed four-archive development subset for live corrections."""
from pathlib import Path
import sys
import time
import numpy as np
from itertools import combinations
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from calibration_1306.train import SEEDS,read,save,digest,items

MAIN='corrected'


def prior(name):
    folder=ROOT.parent/'comparisons_1307/results'
    assert digest(folder/name)==read(folder/'records.json')[name]
    return read(folder/name)


def train():
    return prior('fit.json')['14'][:4]


def universe(t,mass):
    p=t['visible']
    maps=[p]
    for i,j in combinations(range(14),2):
        r=p.copy()
        r[i],r[j]=r[j],r[i]
        maps.append(r)
    q=t['questions']
    tests=items(14,3)
    def project(xs):
        bits=(np.array(xs)[:,None]>>np.arange(14))&1
        return (1<<np.array(maps))@bits.T
    nn=np.full(1<<14,-4)
    for code,(a,b) in zip(items(14,2)+tests,mass,strict=True):
        if .9<=a<=1.1 and b<=.1:
            nn[code]=0
        elif .9<=b<=1.1 and a<=.1:
            nn[code]=1
    base=nn[project(q)]
    assert base.min()>=0
    u,v=np.array(list(combinations(range(len(q)),2))).T
    bank=np.column_stack([base,base[:,u]^base[:,v]]).astype(np.int8)
    return bank,nn[project(tests)]


def teacher(t):
    p=t['visible'].copy()
    i,j=t['change'][:2]
    p[i],p[j]=p[j],p[i]
    tab=dict(zip(t['codes'],t['values']))
    def get(x):
        return tab.get(sum(1<<v for k,v in enumerate(p) if x>>k&1),-3)
    bits=list(map(get,t['questions']))
    return bits+[a^b for a,b in combinations(bits,2)],list(map(get,items(14,3)))


def select(bank,live):
    if len(live)<2:
        return None
    count=bank[live].sum(0)
    priority=np.minimum(count,len(live)-count)
    return int(priority.argmax()) if priority.max()>0 else None


def filter_history(bank,asked,values,rewrite=False):
    live=np.arange(len(bank))
    used=[]
    for addr,y in zip(asked,values):
        if addr is None:
            continue
        if rewrite:
            addr=select(bank,live)
            if addr is None:
                break
        used.append(addr)
        live=live[bank[live,addr]==y]
    return live,used


def recall(test,live):
    if len(live)==0:
        return [-4]*test.shape[1]
    v=test[live]
    return np.where((v[0]>=0)&(v==v[0]).all(0),v[0],-4).tolist()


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
