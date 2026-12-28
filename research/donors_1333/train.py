"""Marginalize conditional transfer at state and population levels."""
from pathlib import Path
from itertools import product
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from stopping_1331.train import read,save,digest,SEEDS,fingerprint,Evidence,fit_model,memory
MAIN='adaptive'
CASES=('stable','cycle','merged','private','hybrid')
ARMS=('original','recode','copy','independent','forced','adaptive')


def train():
    return dict(seed=761333,count=48)


def tasks(fit):
    rng=np.random.default_rng(fit['seed'])
    addresses=list(product(range(3),repeat=3))
    contexts=list(product(range(3),repeat=2))[1:]
    for i in range(fit['count']):
        ids=[addresses[j] for j in rng.permutation(27)[:24]]
        labels=rng.permutation(1000)[:6].tolist()
        start=np.r_[rng.permutation(18)%6,rng.permutation(6)].tolist()
        chosen=[rng.permutation(8)[:2] for _ in range(18)]
        field=int(rng.integers(2))
        trigger=int(rng.integers(1,3))
        mapping=(np.arange(6)+rng.integers(1,6,size=6))%6
        own=(np.array(start)+rng.integers(1,6,size=24))%6
        public=set(rng.permutation(6)[:3])
        for case in CASES:
            def event(k,c):
                s=start[k]
                if case=='stable' or c[field]!=trigger:
                    dest=s
                elif case=='cycle':
                    dest=(s+1)%6
                elif case=='merged' or (case=='hybrid' and s in public):
                    dest=mapping[s]
                else:
                    dest=own[k]
                return ids[k]+c,labels[dest]
            anchors=[event(k,(0,0)) for k in range(24)]
            teaching=[event(k,contexts[j]) for k,pair in enumerate(chosen) for j in pair]
            test=[event(k,c) for k in range(18,24) for c in contexts]
            yield f'{case}/{i}',anchors+teaching,*map(list,zip(*test))


def posterior(rows,questions):
    anchors={x[:3]:y for x,y in rows if x[3:]==(0,0)}
    labels=sorted(set(anchors.values()))
    assert len(labels)==6
    index={y:i for i,y in enumerate(labels)}
    old=[index[anchors[q[:3]]] for q in questions]
    assert all(x[:3] not in {q[:3] for q in questions} for x,_ in rows if x[3:]!=(0,0))
    eye=np.eye(6)
    dist=np.zeros((5,len(questions),6))
    norm=np.zeros(5)
    fractions=np.arange(5)/4
    for col,val in [(3,-1),(3,1),(3,2),(4,1),(4,2)]:
        seen=[{} for _ in labels]
        for x,y in rows:
            addr=x[:3]
            src=index[anchors[addr]]
            if (x[col]==val)!=(index[y]!=src):
                break
            if x[col]==val and seen[src].setdefault(addr,index[y])!=index[y]:
                break
        else:
            counts=np.array([len(d) for d in seen])
            agreed=np.array([len(set(d.values()))<=1 for d in seen])
            pooled=np.where(counts==0,1.,agreed*.2)
            a=fractions[:,None]*pooled
            b=(1-fractions[:,None])*(.2**counts)
            likelihood=(a+b).prod(axis=1)
            norm+=likelihood
            share=np.divide(a,a+b,out=np.zeros_like(a),where=a+b>0)
            for r,(q,s) in enumerate(zip(questions,old)):
                pred=eye[s]
                if q[col]==val:
                    pred=(1-eye[s])/5
                    if counts[s] and agreed[s]:
                        dest=next(iter(seen[s].values()))
                        pred=pred+share[:,s,None]*(eye[dest]-pred)
                dist[:,r]+=likelihood[:,None]*pred
    def combine(which):
        weight=norm[which].sum()
        p=dist[which].sum(0)/weight if weight else np.zeros((len(questions),6))
        return np.column_stack([p,np.full(len(questions),float(weight==0))])
    return dict(adaptive=combine(slice(None)),independent=combine([0]),forced=combine([4]),
                copy=np.column_stack([eye[old],np.zeros(len(old))]))


def infer(mem,models,questions):
    rows=mem.active()
    anchors={x[:3]:y for x,y in rows if x[3:]==(0,0)}
    def recode(x):
        return (anchors[x[:3]],)+x[3:]
    reduced=memory([(recode(x),y) for x,y in rows])
    labels=sorted(mem.labels)
    p=posterior(rows,questions)
    p['original']=mem.infer(models,questions)['learned'][1]
    p['recode']=reduced.infer(models,list(map(recode,questions)))['learned'][1]
    result={}
    for arm,v in p.items():
        assert np.allclose(v.sum(1),1,rtol=0,atol=1e-11)
        acts=[labels[j] if j<6 and row[j]>=.75-1e-12 else -1 for row,j in zip(v,v.argmax(1))]
        result[arm]=dict(actions=acts,p=np.rint(v*1e7).astype(int).tolist())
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
    print('Locked evaluation archives',len(result))
