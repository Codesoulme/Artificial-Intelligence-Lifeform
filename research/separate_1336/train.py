"""Calibrate separate accept decisions for retaining or replacing an old answer."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from riskcap_1335.train import (read,save,digest,SEEDS,fingerprint,Evidence,memory,
                                mixed,arrays,infer,CASES,GRID)
MAIN='net'


def fit_model(seed):
    params,trace=mixed(seed)
    return {'net':params},trace


def tasks(spec):
    rng=np.random.default_rng(spec['seed'])
    for k in spec['widths']:
        n=3*k
        for i in range(spec['count']):
            vocab=rng.permutation(1000)[:k]
            old=rng.permutation(n)%k
            positions=rng.permutation(n)[:n//2]
            own=(old+rng.integers(1,k,n))%k
            group=(np.arange(k)+rng.integers(1,k,k))%k
            person=rng.random(n)
            joint=rng.random(k)
            tied=rng.random(k)
            for p,r in CASES:
                linked=np.where(joint<p/100,group,np.arange(k))
                separate=np.where(person<p/100,own,old)
                new=np.where(tied[old]<r/100,linked[old],separate)
                rows=[((j,0),int(vocab[s])) for j,s in enumerate(old)]
                rows.extend(((int(j),1),int(vocab[new[j]])) for j in positions)
                yield f'{k}/{p}-{r}/{i}',rows,vocab[new].tolist(),(tied[old]<r/100).tolist()


def marginal(old,new,labels,ids):
    k=len(labels)
    p,r=np.array(CASES).T/100
    eye=np.eye(k)
    base=(1-p[:,None,None])*eye+p[:,None,None]*(1-eye)/(k-1)
    weights=np.ones(len(p))
    predictions=base.copy()
    for index,s in enumerate(labels):
        votes=[labels.index(v) for j,v in new.items() if old[j]==s]
        if not votes:
            continue
        dist=base[:,index]
        left=r*dist[:,votes[0]] if len(set(votes))==1 else np.zeros_like(p)
        right=(1-r)*dist[:,votes].prod(1)
        mass=left+right
        weights*=mass
        share=np.divide(left,mass,out=np.zeros_like(p),where=mass>0)
        predictions[:,index]+=share[:,None]*(eye[votes[0]]-dist)
    assert weights.sum()>0
    q=np.tensordot(weights/weights.sum(),predictions,axes=1)
    assert np.allclose(q.sum(1),1,atol=1e-12,rtol=0)
    return np.rint(np.round(q[[labels.index(old[i]) for i in ids]]*1e7,7)).astype(int)


def selections(counts):
    options=[]
    for i,a in enumerate(GRID):
        for j,b in enumerate(GRID):
            grouped=counts[:,0,i]+counts[:,1,j]
            if 100*grouped[:,1].max()<=3*576:
                ok,err=map(int,grouped.sum(0))
                options.append((ok,-err,a,b))
    one=max(x for x in options if x[2]==x[3])
    return dict(one=list(one[2:]),two=list(max(options)[2:]),counts=counts.tolist())


def calibrate(params):
    counts={name:np.zeros((10,2,len(GRID),2),dtype=int) for name in ('net','mix')}
    for key,rows,gold,_ in tasks(dict(seed=861336,count=64,widths=[6])):
        case=CASES.index(tuple(map(int,key.split('/')[1].split('-'))))
        old,new,labels=arrays(rows)
        ids=[j for j in range(len(old)) if j not in new]
        for name,p in [('net',np.array(infer(rows,params)['p'])[ids]),('mix',marginal(old,new,labels,ids))]:
            best=np.array(labels)[p.argmax(1)]
            correct=best==np.array(gold)[ids]
            change=best!=np.array(old)[ids]
            acts=p.max(1)[:,None]>=np.array(GRID)
            for side in (0,1):
                counts[name][case,side,:,0]+=acts[correct&(change==side)].sum(0)
                counts[name][case,side,:,1]+=acts[~correct&(change==side)].sum(0)
    return {k:selections(x) for k,x in counts.items()}


def train():
    return dict(frozen={str(s):calibrate(fit_model(s)[0]['net']) for s in SEEDS},
                test=dict(seed=761336,count=64,widths=[6,8]))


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
