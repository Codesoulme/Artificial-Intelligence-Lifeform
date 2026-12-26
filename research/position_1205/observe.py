"""Frozen SPORA T. Position probes observe, never supply, native keys."""
import argparse
import sys
from pathlib import Path
from time import perf_counter_ns as now
from types import FunctionType
from itertools import combinations
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'localize_1204'))
from intervene import net,prior,archive,guard,load,OPTIONS,fingerprint,close,token,digest,distance

ORDERS=('ABC','BAC','ACB','CAB','BCA','CBA')


def stop():
    guard()
    if any((d/'STOP').exists() for d in (HERE,HERE/'evidence')):raise SystemExit('STOP')


def survey():
    observed={}
    def watch(x,p,i,*args):
        assert i in (2,4) and i not in observed and x.shape==(8,3,net.D)
        # Apply the same write projection separately at each position, with
        # the native (batch, D) matrix multiplication shape. No substitutions.
        v=net.norm(x);proj=p[f'm{i}.key']
        vectors=np.stack([(net.direction(v[:,j]@proj)*1.6).v for j in range(3)],axis=1)
        original=net.memory(x,p,i,*args)
        assert np.isfinite(vectors).all()
        assert np.max(np.abs(vectors[:,2]-original[3].v[:,0]))<=1e-4
        observed[i]=vectors
        return original
    f=net.forward
    variant=FunctionType(f.__code__,dict(f.__globals__,memory=watch),f.__name__,f.__defaults__,f.__closure__)
    variant.__kwdefaults__=f.__kwdefaults__
    return variant,observed


def read(p,state,x):
    zeros=np.zeros(x.shape[:2],int)
    result=net.forward(p,(x,zeros,zeros+1,zeros,0,OPTIONS),mode='off',state=state,tick=stop)
    assert np.isfinite(result['scores']).all() and fingerprint(state)==fingerprint(result['state'])
    return result['scores']


def capture(p,order,cue,first,reference,storage):
    idx=['ABC'.index(c) for c in order]
    starts=[(token(j,cue),y) for j in (first,first+1) for y in range(4)]
    x=np.array([[s] for s,y in starts])[:,:,idx]
    state=net.start(p,8);original=fingerprint(state);updated=None
    try:
        guess=read(p,state,x)[:,0]
        flags=np.ones((len(x),1),int);labels=np.array([[y+1] for s,y in starts])
        batch=(x,flags,labels,flags,1,OPTIONS)
        watched,obs=survey();result=watched(p,batch,state=state,mode='exact',tick=stop)
        updated=result['state'];mark=fingerprint(updated)
        baseline=net.forward(p,batch,state=state,mode='exact',tick=stop)
        assert mark==fingerprint(baseline['state']) and result['scores'].tobytes()==baseline['scores'].tobytes()
        for v in baseline['state'].values():v.fill(0)
        assert fingerprint(updated)==mark
        qs=np.array([[token(j^8,cue),token(j^2,cue)] for j in (first,first+1) for _ in range(4)])
        tests=np.concatenate((qs,qs[:,:,idx]),axis=1)
        pre=read(p,state,tests);post=read(p,updated,tests)
        assert mark==fingerprint(updated) and original==fingerprint(state)
        rows=[];errors=[];positions={};key_gap=0.
        for layer in (2,4):
            observed=obs[layer].astype(np.float64);native=result['keys'][f'm{layer}.'][:,0].astype(np.float64)
            key_gap=max(key_gap,float(np.max(np.abs(observed[:,2]-native))))
            observed[:,2]=native
            for offset in (0,4):
                key_gap=max(key_gap,float(np.max(np.abs(observed[offset:offset+4]-observed[offset]))))
            positions[str(layer)]=observed[::4].tolist()
        assert key_gap<=1e-4
        for i,(s,y) in enumerate(starts):
            init=digest(state,i);after=digest(updated,i);ref=reference[s,y]
            assert init==ref['initial'] and init!=after
            assert ref['queries'][1:3]==qs[i].tolist()
            errors.append(close(pre[i,:2],ref['frozen'][1:3]))
            if order=='ABC':
                assert after==ref['updated']
                errors.extend([close(guess[i],ref['prediction']),close(post[i,:2],ref['after'][1:3]),
                               close(pre[i,:2],pre[i,2:]),close(post[i,:2],post[i,2:])])
            rows.append(dict(input=x[i,0].tolist(),support=s,receipt=y,initial=init,updated=after,
                             first=guess[i].tolist(),queries=tests[i].tolist(),pre=pre[i].tolist(),post=post[i].tolist()))
        for k in storage:storage[k][first*4:first*4+8]=updated[k]
        return rows,positions,max(errors),key_gap
    finally:
        for group in (state,updated or {}):
            for v in group.values():v.fill(0)


def distances(state,layer):
    def diff(i,j):return distance(state,state,layer,i,j)
    outputs={}
    for attr,mask in [('A',8),('B',2)]:
        outputs[attr]=[[j,j^mask,*[diff(j*4+y,(j^mask)*4+y) for y in range(4)]] for j in range(16) if j<j^mask]
    outputs['feedback']=[[diff(j*4+y,j*4+z) for y,z in combinations(range(4),2)] for j in range(16)]
    return outputs


def run(dest,checkpoint,seed,method,cue,order):
    stop();begin=now();(p,m,v),meta=load(checkpoint,seed,method,96);del m,v
    assert meta==archive(f'{seed}-{method}-s96','train.json')
    for a in p.values():a.flags.writeable=False
    key=f'{seed}-{method}-c{cue}';ref=archive(key,'trace.json.gz')
    assert ref['shared']==meta['finish'][0]==fingerprint(p)
    reference={(tuple(r['question']),r['receipt']):r for batch in ref['batches'] for r in batch['rows']}
    assert len(reference)==64
    storage={k:np.empty((64,net.K,net.K),dtype=p['tokens'].dtype) for k in ('m2.F1','m2.F2','m4.F1','m4.F2')}
    rows=[];keys={'2':[],'4':[]};errors=[];gaps=[]
    try:
        for first in range(0,16,2):
            stop();cases,obs,err,gap=capture(p,order,cue,first,reference,storage)
            for k in keys:keys[k].extend(obs[k])
            rows.extend(cases);errors.append(err);gaps.append(gap)
        dist={str(i):distances(storage,i) for i in (2,4)}
    finally:
        for v in storage.values():v.fill(0)
    assert len(rows)==64 and fingerprint(p)==ref['shared']
    dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'order.json.gz',dict(key=key,shared=ref['shared'],order=order,rows=rows,keys=keys,
                                         dist=dist,errors=errors,gaps=gaps))
    prior.dump(dest/'time.json',dict(ns=now()-begin))
    print(key,order,'max error',max(errors),'key gap',max(gaps),flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dest',type=Path);cli.add_argument('checkpoint',type=Path)
    cli.add_argument('seed',type=int,choices=(282000,283000));cli.add_argument('method',choices=('full','exclude'))
    cli.add_argument('cue',type=int,choices=(34,35));cli.add_argument('order',choices=ORDERS)
    run(**vars(cli.parse_args()))
