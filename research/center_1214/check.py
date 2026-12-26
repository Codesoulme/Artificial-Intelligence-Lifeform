"""Check frozen checkpoints, private-state isolation, reference arithmetic and gradients."""
from pathlib import Path
import argparse
from time import perf_counter_ns
import numpy as np
from center import (project,net,learn,prior,restore,unchanged,run,stop,SEEDS,TRAINED,
                    fingerprint,schedule,lesson,references)


def direct(p,w,arm,questions,ref,state,record):
    # Separate implementation using scalar queries and NumPy, without the tensor tape.
    def norm(v):return v/np.sqrt(np.mean(v*v)+1e-5)
    def gelu(v):return v*(1+np.tanh(.7978845608028654*(v+.044715*v**3)))*.5
    errors=[]
    for k in ('m2','m4'):
        b=k+'.';qs=[]
        for a,d,c in questions:
            key=p['tokens'][c] if arm=='cue' else p['position'][2]
            alpha=1/(1+np.exp(-(norm(key)@w)[0]))
            x=alpha*norm(p['tokens'][a]+p['position'][0])+(1-alpha)*norm(p['tokens'][d]+p['position'][1])
            z=x@p[b+'q'];qs.append(1.6*z/np.sqrt(z@z+1e-6))
        errors.append(float(np.max(abs(np.asarray(qs)-ref[k]))))
        assert not record[b][:,0].any()
        for i in range(3):
            def read(q,f,g):return gelu(q@f)@g
            expected=np.mean([read(q,state[b+'F1'][i],state[b+'F2'][i])-read(q,p[b+'F1'],p[b+'F2']) for q in qs],axis=0)
            errors.append(float(np.max(abs(expected-record[b][i,1]))))
    assert max(errors)<=1e-5
    return errors


def trial(p,w,update,ref,meta,cue):
    seed=meta['seed'];arm=meta['arm'];i,rows=next((i,v) for i,v in enumerate(schedule(seed)) if v[0][1][2]==cue)
    data=lesson(rows);x,s,y,mask,n,opt=data
    original=project.run(p,w,arm,update,data,grad=True)
    off=run(p,w,arm,update,data,None,grad=True)
    assert learn.signature(off)==learn.signature(original)
    assert fingerprint(off['projection'])==fingerprint(original['projection'])
    on=run(p,w,arm,update,data,ref,grad=True)
    err=direct(p,w,arm,meta['questions'],ref,on['state'],on['centers'])
    def vary(j):
        z=y.copy();z[:2,j]=z[:2,j]%4+1
        return run(p,w,arm,update,(x,s,z,mask,n,opt),ref)
    future=vary(1);past=vary(0)
    before=learn.signature(off);active=learn.signature(on);changed=learn.signature(past);later=learn.signature(future)
    assert active['state']==before['state']==later['state']!=changed['state']
    assert active['keys']==before['keys']==later['keys']==changed['keys']
    assert active['scores']==later['scores'] and active['scores']!=changed['scores']
    assert active['scores'][2]==before['scores'][2] and all(a[0]==b[0]==z[0] for a,b,z in zip(active['scores'],before['scores'],changed['scores']))
    diffs=np.max(abs(on['scores'][:2,1]-off['scores'][:2,1]),axis=-1);assert min(diffs)>0
    blank=run(p,w,arm,update,data,ref,mode='off',grad=True)
    assert all(not a.any() for a in blank['projection'].values())
    assert np.array_equal(blank['scores'],net.forward(p,data,mode='off',tick=stop)['scores'])
    assert fingerprint(blank['state'])==fingerprint(net.start(p,3))
    dbl={k:v.astype(float) for k,v in p.items()};u={k:v.astype(float) for k,v in update.items()}
    gate=w.astype(float);anchors=references(dbl,gate,arm,meta['questions'])
    model=run(dbl,gate,arm,u,data,anchors,grad=True);rng=np.random.default_rng(seed+cue)
    tests={}
    for k,g in model['projection'].items():
        power=float(np.linalg.norm(g));assert power>=1e-8;tests[k]=[]
        rnd=rng.normal(size=g.shape)
        for direction in (g/power,rnd/np.linalg.norm(rnd)):
            vals=[]
            for sign in (-1,1):
                d={**u,k:u[k]+sign*1e-5*direction};vals.append(run(dbl,gate,arm,d,data,anchors)['loss'])
            target=float(np.vdot(g,direction));error=abs((vals[1]-vals[0])/2e-5-target)
            assert error<=1e-7
            tests[k].append(dict(samples=vals,target=target,error=error,norm=power))
    return dict(cue=cue,step=i+1,rows=rows,errors=err,diffs=diffs.tolist(),tests=tests,
        original=before,active=active,changed=changed,future=later,offGrad=fingerprint(off['projection']),
        originalGrad=fingerprint(original['projection']),native=blank['scores'].tolist())


def check(dest,base,gate,seed,arm,trained):
    start=perf_counter_ns();p,w,u,ref,meta=restore(base,gate,seed,arm,trained)
    data=[trial(p,w,u,ref,meta,c) for c in (34,35)]
    unchanged(meta,p,w,u,ref);stop();dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'check.json',dict(**meta,trials=data,anchors={k:v.tolist() for k,v in ref.items()}))
    prior.dump(dest/'time.json',dict(ns=perf_counter_ns()-start));print('center checked',seed,arm,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('dest','base','gate'):cli.add_argument(k,type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS);cli.add_argument('arm',choices=TRAINED)
    cli.add_argument('trained',type=Path)
    check(**vars(cli.parse_args()))
