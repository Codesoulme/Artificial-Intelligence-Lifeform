"""Only the 128 gate parameters receive optimizer updates. Checkpoints are local."""
import argparse,json,gzip
from hashlib import sha256
from time import perf_counter_ns as clock
from pathlib import Path
import numpy as np
from pool import HERE,EX,SEEDS,TRAINED,run,stop,fit,prior,net,fingerprint,lesson,blind,schedule


def archive(key):
    root=EX/'results';raw=(root/key).read_bytes();packed=key.endswith('.gz')
    if not packed:raw=raw.replace(b'\r\n',b'\n')
    assert sha256(raw).hexdigest()==json.loads((root/'records.json').read_bytes())[key]
    return json.loads(gzip.decompress(raw) if packed else raw)


def backbone(folder,seed):
    stop();(p,m,v),meta=fit.load(folder,seed,'exclude',96);del m,v
    assert meta==archive(f'{seed}-exclude-s96/train.json')
    for a in p.values():a.flags.writeable=False
    return p,meta['finish'][0]


def match(a,b):
    assert a.shape==b.shape and np.array_equal(a.argmax(-1),b.argmax(-1))
    gap=float(abs(a-b).max());assert gap<=1e-4
    return gap


def signature(r):
    return dict(scores=r['scores'].tolist(),loss=r['loss'],details=r['details'],state=fingerprint(r['state']),keys=fingerprint(r['keys']))


def preflight(seed,p,cue):
    i,rows=next((i,r) for i,r in enumerate(schedule(seed)) if r[0][1][2]==cue)
    x,source,y,write,n,options=data=lesson(rows);w=np.zeros((net.D,1),np.float32)
    native=net.forward(p,data,mode='off',tick=stop)
    checks={};zero=net.start(p,3);initial=fingerprint(zero)
    for arm in TRAINED:
        r=run(p,w,arm,data,grad=True);off=run(p,w,arm,data,mode='off')
        assert np.all(r['alpha']==.5) and fingerprint(off['state'])==initial
        gaps=[match(off['scores'],native['scores']),match(r['scores'][:,0],native['scores'][:,0])]
        query=blind(x[:,:1]);observed=(query[0],source[:,:1],*query[2:])
        single=run(p,w,arm,observed,mode='off');ask=run(p,w,arm,query,mode='off')
        n0=net.forward(p,query,mode='off',tick=stop)['scores']
        n1=net.forward(p,observed,mode='off',tick=stop)['scores']
        gaps.extend([match(single['scores'],r['scores'][:,:1]),match(n1,single['scores']),match(n0,ask['scores'])])
        diff=ask['scores']-r['scores'][:,:1];sourceOnly=n0-n1
        residual=float(abs(diff-sourceOnly).max());assert residual<=1e-4
        if seed==282000 and cue==34:
            assert abs(diff).max()>1e-4 and abs(sourceOnly).max()>1e-4
            assert np.array_equal(ask['scores'].argmax(-1),r['scores'][:,:1].argmax(-1))
        assert all(np.array_equal(a[2],zero[k][2]) for k,a in r['state'].items())
        def change(j):
            z=y.copy();z[:2,j]=z[:2,j]%4+1
            return run(p,w,arm,(x,source,z,write,n,options))
        future=change(1);now=change(0);mark=fingerprint(r['state'])
        assert np.array_equal(r['scores'],future['scores']) and fingerprint(future['state'])==mark
        assert np.array_equal(now['scores'][:,0],r['scores'][:,0]) and fingerprint(now['state'])!=mark
        assert not np.array_equal(now['scores'][:2,1],r['scores'][:2,1])
        a,b,c=rows;alt=next(k for k in range(4) if k not in b[2:]);other=run(p,w,arm,lesson((a,(*b[:3],alt),c)),grad=True)
        assert signature(other)==signature(r) and np.array_equal(other['gateGrad'],r['gateGrad'])
        raw=p['tokens'][x[:,:,:2]].astype(float)+p['position'][:2].astype(float)
        avg=(raw/np.sqrt(np.mean(raw**2,-1,keepdims=True)+1e-5)).mean(2)
        key_errors=[]
        for name,z in r['keys'].items():
            vec=avg@p[name+'q'].astype(float);expected=1.6*vec/np.sqrt(np.sum(vec**2,-1,keepdims=True)+1e-6)
            key_errors.append(float(np.max(abs(expected-z))))
        assert max(key_errors)<1e-5
        d={k:v.astype(float) for k,v in p.items()};z=w.astype(float);double=run(d,z,arm,data,grad=True)
        g=double['gateGrad'];mag=float(np.linalg.norm(g));assert mag>=1e-8,(seed,cue,arm,mag)
        rnd=np.random.default_rng(seed+cue).standard_normal(g.shape);derivatives=[]
        for u in (g/mag,rnd/np.linalg.norm(rnd)):
            vals=[run(d,z+j*1e-5*u,arm,data)['loss'] for j in (-1,1)]
            deriv=float(np.vdot(g,u));err=abs((vals[1]-vals[0])/2e-5-deriv)
            assert err<=1e-7,(arm,err)
            derivatives.append(dict(samples=vals,analytic=deriv,error=err))
        del d
        checks[arm]=dict(original=signature(r),alternate=signature(other),grad=[fingerprint({'w':v['gateGrad']}) for v in (r,other)],
                         source0=ask['scores'].tolist(),native0=n0.tolist(),native1=n1.tolist(),cross=float(abs(diff).max()),sourceGap=float(abs(sourceOnly).max()),residual=residual,
                         initial=initial,off=fingerprint(off['state']),gaps=gaps,blind=single['scores'].tolist(),
                         future=signature(future),changed=signature(now),keyErrors=key_errors,norm=mag,derivatives=derivatives)
    assert checks['cue']['original']==checks['constant']['original']
    return dict(step=i+1,rows=rows,cue=cue,alternate=alt,arms=checks)


def digest(arrays):return fingerprint(dict(zip(('w','m','v'),arrays,strict=True)))


def resume(folder,seed,arm,end,shared):
    rec=json.loads((folder/'train.json').read_bytes())
    assert (rec['seed'],rec['arm'],rec['end'],rec['shared'])==(seed,arm,end,shared)
    with np.load(folder/'shared.npz',allow_pickle=False) as f:arrays=[f[k] for k in ('w','m','v')]
    assert digest(arrays)==rec['finish'] and all(a.shape==(128,1) and a.dtype==np.float32 for a in arrays)
    return arrays


def train(dest,checkpoint,seed,arm,start,previous):
    begin=clock();p,shared=backbone(checkpoint,seed);stop()
    if arm=='check':
        trials=[preflight(seed,p,c) for c in (34,35)]
        assert fingerprint(p)==shared;dest.mkdir(parents=True,exist_ok=False)
        prior.dump(dest/'check.json',dict(seed=seed,shared=shared,trials=trials))
    else:
        w,m,v=resume(previous,seed,arm,start,shared) if start else [np.zeros((128,1),np.float32) for _ in range(3)]
        initial=digest((w,m,v));records=[];steps=schedule(seed)
        reference=archive(f'{seed}-exclude-s{start+24}/train.json')['records']
        for j,row in enumerate(steps[start:start+24]):
            stop();i=j+start+1;assert json.loads(json.dumps(row))==reference[j]['rows']
            r=run(p,w,arm,lesson(row),grad=True)
            before=fingerprint({'w':w});norm=net.adam({'w':w},{'w':r['gateGrad']},{'w':m},{'w':v},i,.001)
            records.append(dict(step=i,rows=row,loss=r['loss'],detail=r['details'],norm=norm,alpha=r['alpha'].tolist(),
                 scores=r['scores'].tolist(),state=fingerprint(r['state']),before=before,after=fingerprint({'w':w})))
        assert fingerprint(p)==shared and np.isfinite(w).all()
        dest.mkdir(parents=True,exist_ok=False);np.savez(dest/'shared.npz',w=w,m=m,v=v)
        prior.dump(dest/'train.json',dict(seed=seed,shared=shared,arm=arm,start=start,end=start+24,
                   begin=initial,finish=digest((w,m,v)),records=records))
    stop();prior.dump(dest/'time.json',dict(ns=clock()-begin));print(seed,arm,start,'ok',flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('dest',type=Path);cli.add_argument('checkpoint',type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS);cli.add_argument('arm',choices=('check',*TRAINED))
    cli.add_argument('start',type=int,choices=(0,24,48,72),nargs='?',default=0);cli.add_argument('previous',type=Path,nargs='?')
    train(**vars(cli.parse_args()))
