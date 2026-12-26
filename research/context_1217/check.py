"""Check frozen checkpoints, private-state isolation, reference arithmetic and gradients."""
from pathlib import Path
import argparse
from time import perf_counter_ns
import numpy as np
from context_key import (project,net,learn,prior,restore,unchanged,run,stop,SEEDS,TRAINED,
                    fingerprint,schedule,lesson)


def direct(p,w,arm,tokens,keys):
    def norm(v):
        x=v.astype(float)
        return x/np.sqrt(np.mean(x*x)+1e-5)
    errors=[]
    for k in ('m2.','m4.'):
        rows=[]
        for a,b,c in tokens.reshape(-1,3):
            cue=norm(p['tokens'][c])
            g=cue if arm=='cue' else norm(p['position'][2])
            alpha=1/(1+np.exp(-(g@w)[0]))
            va=norm(p['tokens'][a]+p['position'][0])
            vb=norm(p['tokens'][b]+p['position'][1])
            u=(alpha*va+(1-alpha)*vb)*cue
            z=u@p[k+'q']
            rows.append(1.6*z/np.sqrt(z@z+1e-6))
        expected=np.array(rows).reshape(*tokens.shape[:2],64)
        errors.append(float(np.max(abs(expected-keys[k]))))
    assert max(errors)<=1e-5
    return errors


def trial(p,w,update,meta,cue):
    seed=meta['seed'];arm=meta['arm'];i,rows=next((i,v) for i,v in enumerate(schedule(seed)) if v[0][1][2]==cue)
    data=lesson(rows);x,s,y,mask,n,opt=data
    original=project.run(p,w,arm,update,data,grad=True)
    off=run(p,w,arm,update,data,False,grad=True)
    assert learn.signature(off)==learn.signature(original)
    assert fingerprint(off['projection'])==fingerprint(original['projection'])
    on=run(p,w,arm,update,data,True,grad=True)
    err=direct(p,w,arm,x,on['keys'])
    def vary(j):
        z=y.copy();z[:2,j]=z[:2,j]%4+1
        return run(p,w,arm,update,(x,s,z,mask,n,opt),True)
    future=vary(1);past=vary(0)
    before=learn.signature(off);active=learn.signature(on);changed=learn.signature(past);later=learn.signature(future)
    assert before['state']!=active['state']==later['state']!=changed['state']
    assert before['keys']!=active['keys']==later['keys']==changed['keys']
    assert active['scores']==later['scores'] and active['scores']!=changed['scores']
    assert active['scores'][2]==before['scores'][2] and all(a[0]==b[0]==z[0] for a,b,z in zip(active['scores'],before['scores'],changed['scores']))
    diffs=np.max(abs(on['scores'][:2,1]-off['scores'][:2,1]),axis=-1);assert min(diffs)>0
    blank=run(p,w,arm,update,data,True,mode='off',grad=True)
    assert all(not a.any() for a in blank['projection'].values())
    assert np.array_equal(blank['scores'],net.forward(p,data,mode='off',tick=stop)['scores'])
    assert fingerprint(blank['state'])==fingerprint(net.start(p,3))
    dbl={k:v.astype(float) for k,v in p.items()};u={k:v.astype(float) for k,v in update.items()}
    gate=w.astype(float)
    model=run(dbl,gate,arm,u,data,True,grad=True);rng=np.random.default_rng(seed+cue)
    tests={}
    for k,g in model['projection'].items():
        power=float(np.linalg.norm(g));assert power>=1e-8;tests[k]=[]
        rnd=rng.normal(size=g.shape)
        for direction in (g/power,rnd/np.linalg.norm(rnd)):
            vals=[]
            for sign in (-1,1):
                d={**u,k:u[k]+sign*1e-5*direction};vals.append(run(dbl,gate,arm,d,data,True)['loss'])
            target=float(np.vdot(g,direction));error=abs((vals[1]-vals[0])/2e-5-target)
            assert error<=1e-7
            tests[k].append(dict(samples=vals,target=target,error=error,norm=power))
    return dict(cue=cue,step=i+1,rows=rows,errors=err,diffs=diffs.tolist(),tests=tests,
        original=before,active=active,changed=changed,future=later,offGrad=fingerprint(off['projection']),
        originalGrad=fingerprint(original['projection']),native=blank['scores'].tolist())


def check(dest,base,gate,seed,arm,trained):
    start=perf_counter_ns();p,w,u,meta=restore(base,gate,seed,arm,trained)
    data=[trial(p,w,u,meta,c) for c in (34,35)]
    unchanged(meta,p,w,u);stop();dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'check.json',dict(**meta,trials=data))
    prior.dump(dest/'time.json',dict(ns=perf_counter_ns()-start));print('context checked',seed,arm,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('dest','base','gate'):cli.add_argument(k,type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS);cli.add_argument('arm',choices=TRAINED)
    cli.add_argument('trained',type=Path)
    check(**vars(cli.parse_args()))
