"""Compare matched classifiers with feedback calibration away from the test set."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from epochs_1334.train import (read,save,digest,SEEDS,fingerprint,Evidence,memory,
                              features,gradient,fit_model as original,arrays,infer)
MAIN='new'
GRID=(7500000,8000000,8500000,9000000,9250000,9500000,9750000,9900000,9950000,9990000,10100000)
CASES=[(0,0)]+[(p,r) for p in (20,50,100) for r in (0,50,100)]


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
                yield f'{k}/{p}-{r}/{i}',rows,vocab[new].tolist()


def batch(rng):
    old=np.tile(np.arange(18)%6,(64,1))
    p=rng.choice([0.,.2,.5,1.],size=(64,1))
    r=rng.choice([0.,.5,1.],size=(64,1))
    own=(old+rng.integers(1,6,size=old.shape))%6
    common=(np.arange(6)+rng.integers(1,6,size=(64,6)))%6
    steady=np.where(rng.random(common.shape)<p,common,np.arange(6))
    private=np.where(rng.random(old.shape)<p,own,old)
    new=np.where(np.tile(rng.random(common.shape)<r,(1,3)),np.tile(steady,(1,3)),private)
    known=rng.random(old.shape).argsort(1)<9
    query=rng.integers(18,size=64)
    return features(old,np.where(known,new,-1),query,6),new[np.arange(64),query]


def mixed(seed):
    rng=np.random.default_rng(seed)
    params=[rng.normal(0,.18,(11,16)),rng.normal(0,.18,16)]
    avg=[0,0]
    sq=[0,0]
    trace=dict(gradient=[],loss=[])
    for step in range(1,601):
        sample=batch(rng)
        loss,grads=gradient(params,*sample)
        if step in (1,150,300,600):
            trace['loss'].append(loss)
        if step==1:
            for w,g in zip(params,grads):
                idx=np.unravel_index(abs(g).argmax(),g.shape)
                start=w[idx]
                w[idx]=start+1e-5
                hi=gradient(params,*sample)[0]
                w[idx]=start-1e-5
                lo=gradient(params,*sample)[0]
                w[idx]=start
                trace['gradient'].append(float(abs(g[idx]-(hi-lo)/2e-5)))
            assert max(trace['gradient'])<1e-6
        for j,(w,g) in enumerate(zip(params,grads)):
            avg[j]=.9*avg[j]+.1*g
            sq[j]=.999*sq[j]+.001*g*g
            w-=.015*(avg[j]/(1-.9**step))/(np.sqrt(sq[j]/(1-.999**step))+1e-8)
    return params,trace


def fit_model(seed):
    models={'old':original(seed),'new':mixed(seed)}
    return {k:v[0] for k,v in models.items()},{k:v[1] for k,v in models.items()}


def calibrate(models):
    totals={name:{} for name in models}
    for key,rows,gold in tasks(dict(seed=861335,count=64,widths=[6])):
        case=key.split('/')[1]
        old,new,labels=arrays(rows)
        ids=[j for j in range(len(old)) if j not in new]
        for name,params in models.items():
            p=np.array(infer(rows,params)['p'])[ids]
            ok=np.array(labels)[p.argmax(1)]==np.array(gold)[ids]
            acts=p.max(1)[:,None]>=np.array(GRID)
            stats=totals[name].setdefault(case,np.zeros((len(GRID),2),dtype=int))
            stats[:,0]+=acts[ok].sum(0)
            stats[:,1]+=acts[~ok].sum(0)
    result={}
    for name,groups in totals.items():
        all_counts=sum(groups.values())
        valid=[i for i in range(len(GRID)) if all(100*z[i,1]<=3*576 for z in groups.values())]
        best=max(valid,key=lambda j:(all_counts[j,0],-all_counts[j,1],GRID[j]))
        result[name]=dict(cut=GRID[best],counts={k:z.tolist() for k,z in groups.items()})
    return result


def train():
    return dict(frozen={str(s):calibrate(fit_model(s)[0]) for s in SEEDS},
                test=dict(seed=761335,count=64,widths=[6,8]))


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
