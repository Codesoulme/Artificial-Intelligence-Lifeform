"""Numerical checks on frozen SPORA T and its two personal-read projections."""
import argparse
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from project import net,pool,learn,prior,load,schedule,lesson,run,zeros,fingerprint,stop,TRAINED,SEEDS


def trial(p,w,seed,arm,cue):
    i,rows=next((i,r) for i,r in enumerate(schedule(seed)) if r[0][1][2]==cue)
    batch=lesson(rows);x,src,y,write,n,opt=batch
    zero=zeros();reference=pool.run(p,w,arm,batch)
    out=run(p,w,arm,zero,batch,grad=True)
    signature=learn.signature(out)
    assert signature==learn.signature(reference) and np.array_equal(reference['alpha'],out['alpha'])
    g=out['projection'];step={k:-v for k,v in g.items()}
    active=run(p,w,arm,step,batch,grad=True);first=out['scores'][:,0];mark=signature['state']
    def check(a):
        assert fingerprint(a['state'])==mark and fingerprint(a['keys'])==signature['keys']
        assert np.array_equal(a['scores'][:,0],first)
        assert np.array_equal(out['scores'][2],a['scores'][2])
    check(active)
    diff=float(abs(active['scores'][:2,1]-out['scores'][:2,1]).max());assert diff>0
    unused=next(k for k in range(4) if k not in rows[1][2:])
    variant=lesson((rows[0],(*rows[1][:3],unused),rows[2]))
    other=run(p,w,arm,step,variant,grad=True)
    assert learn.signature(other)==learn.signature(active) and fingerprint(other['projection'])==fingerprint(active['projection'])
    def vary(j):
        a=y.copy();a[:2,j]=a[:2,j]%4+1
        return run(p,w,arm,step,(x,src,a,write,n,opt))
    future=vary(1);now=vary(0);check(future)
    assert np.array_equal(active['scores'],future['scores']) and fingerprint(now['state'])!=mark
    assert np.array_equal(now['scores'][:,0],first) and not np.array_equal(now['scores'][:2,1],active['scores'][:2,1])
    start=net.start(p,3);off=run(p,w,arm,step,batch,mode='off',grad=True)
    assert all(not v.any() for v in off['projection'].values()) and fingerprint(off['state'])==fingerprint(start)
    assert np.array_equal(off['scores'],pool.run(p,w,arm,batch,mode='off')['scores'])
    assert all(np.array_equal(v[2],start[k][2]) for k,v in out['state'].items())
    dbl={k:a.astype(float) for k,a in p.items()};gate=w.astype(float)
    base=run(dbl,gate,arm,zeros(float),batch,grad=True);rng=np.random.default_rng(seed+cue)
    tests={}
    for k,grad in base['projection'].items():
        mag=float(np.linalg.norm(grad));assert mag>=1e-8
        random=rng.standard_normal(grad.shape);tests[k]=[]
        for d in (grad/mag,random/np.linalg.norm(random)):
            vals=[]
            for sign in (-1,1):
                v=zeros(float);v[k]=sign*1e-5*d
                vals.append(run(dbl,gate,arm,v,batch)['loss'])
            target=float(np.vdot(grad,d));err=abs((vals[1]-vals[0])/2e-5-target)
            assert err<=1e-7,(k,target,err)
            tests[k].append(dict(norm=mag,analytic=target,samples=vals,error=err))
    return dict(cue=cue,step=i+1,rows=rows,reference=signature,active=learn.signature(active),
                permuted=learn.signature(future),feedback=learn.signature(now),off=learn.signature(off),
                diff=diff,grad=fingerprint(g),initial=fingerprint(start),checks=tests)


def check(dest,base,gate,seed,arm):
    begin=perf_counter_ns();p,w,meta=load(base,gate,seed,arm)
    data=[trial(p,w,seed,arm,c) for c in (34,35)]
    assert fingerprint(p)==meta['shared'] and fingerprint({'w':w})==meta['gate']
    stop();dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'check.json',dict(**meta,trials=data));prior.dump(dest/'time.json',dict(ns=perf_counter_ns()-begin))
    print('isolated',seed,arm,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('dest','base','gate'):cli.add_argument(k,type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS);cli.add_argument('arm',choices=TRAINED)
    check(**vars(cli.parse_args()))
