"""Infer mandatory reversals without assuming the number of invalid edits."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
from itertools import combinations,product
from pairloc_1367.train import examples as prior_examples,decisions
MAIN='chain'
METHODS=(MAIN,'one','local','direct','legacy')


def train():
    return dict(seeds=[3761680,4761680],steps=600,panels={
        'six':[5761686,6,9,256],'eight':[5761688,8,12,256],'twelve':[5761692,12,18,256],
        'live':[6761680,6,9,8],'regression':[6761670,6,9,320]})


def examples(u,n,k,count):
    rng=np.random.default_rng(u)
    pairs=list(combinations(range(n),2))
    out=[]
    for i in range(count):
        old=rng.integers(4,size=n)
        now=(old+rng.integers(1,4,size=n))%4
        m=i%4 if i%4<3 else int(rng.integers(3,n+1))
        bad=rng.choice(n,m,replace=False).tolist()
        true=now.copy()
        true[bad]=old[bad]
        obs=[]
        for j in rng.choice(len(pairs),k,replace=False):
            a,b=pairs[j]
            obs.append([a,b,int(true[a]==true[b])])
        out.append(dict(old=old.tolist(),now=now.tolist(),obs=obs,bad=bad))
    return out


def panel(name,args):
    return prior_examples(*args,True) if name=='regression' else examples(*args)


def learn(seed):
    x=np.array([np.r_[np.eye(4)[a],np.eye(4)[b]] for a,b in product(range(4),repeat=2)])
    counts=np.zeros((16,2))
    for r in examples(seed,4,5,512):
        actual=[a if i in r['bad'] else r['now'][i] for i,a in enumerate(r['old'])]
        for a,b,y in r['obs']:
            counts[4*actual[a]+actual[b],y]+=1
    rng=np.random.default_rng(seed+1)
    weights=[rng.normal(0,.3,(8,16)),np.zeros(16),rng.normal(0,.3,16),np.zeros(1)]
    m=[np.zeros_like(w) for w in weights]
    v=[np.zeros_like(w) for w in weights]
    def forward():
        w,b,t,d=weights
        h=np.tanh(x@w+b)
        p=1/(1+np.exp(-(h@t+d)))
        loss=-float((np.log(p)@counts[:,1]+np.log1p(-p)@counts[:,0])/counts.sum())
        return h,p,loss
    initial=forward()[2]
    for step in range(1,601):
        h,p,_=forward()
        delta=(counts.sum(1)*p-counts[:,1])/counts.sum()
        dh=delta[:,None]*weights[2]*(1-h*h)
        for j,g in enumerate((x.T@dh,dh.sum(0),h.T@delta,np.array([delta.sum()]))):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            weights[j]-=.02*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    _,p,loss=forward()
    return dict(counts=counts.astype(int).tolist(),weights=[w.tolist() for w in weights],
                prob=p.tolist(),initial=initial,final=loss)


def constraints(r,table):
    out=[]
    for a,b,y in r['obs']:
        va=(r['now'][a],r['old'][a])
        vb=(r['now'][b],r['old'][b])
        pairs=[(i,j) for i,j in product(range(2),repeat=2)
               if (va[i]==vb[j] if table is None else table[4*va[i]+vb[j]]>=.5)==y]
        out.append((a,b,pairs))
    return out


def local(n,edges,once):
    options=[{0,1} for _ in range(n)]
    while True:
        new=[x.copy() for x in options]
        for a,b,pairs in edges:
            new[a]&={x for x,y in pairs if y in options[b]}
            new[b]&={y for x,y in pairs if x in options[a]}
        if not all(new):
            return []
        if once or new==options:
            return [j for j,d in enumerate(new) if 0 not in d]
        options=new


def chain(n,edges):
    graph=[set() for _ in range(2*n)]
    for a,b,pairs in edges:
        for x,y in product(range(2),repeat=2):
            if (x,y) not in pairs:
                graph[2*a+x].add(2*b+1-y)
                graph[2*b+y].add(2*a+1-x)
    def feasible(start):
        stack=[start]
        seen=set()
        while stack:
            j=stack.pop()
            if j in seen:
                continue
            if (j^1) in seen:
                return False
            seen.add(j)
            stack.extend(graph[j])
        return True
    keep=[feasible(j) for j in range(2*n)]
    if any(not (keep[2*i] or keep[2*i+1]) for i in range(n)):
        return []
    return [i for i in range(n) if not keep[2*i]]


def select(net,legacy,records):
    data=[]
    choices=decisions(legacy,records,'relation')
    for r,old in zip(records,choices,strict=True):
        n=len(r['now'])
        edges=constraints(r,net['prob'])
        data.append(dict(chain=chain(n,edges),one=local(n,edges,True),local=local(n,edges,False),
                         direct=chain(n,constraints(r,None)),legacy=[] if old['choice'] is None else [old['choice']]))
    return data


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
