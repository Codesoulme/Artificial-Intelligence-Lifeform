"""A single write intervention in the frozen four-block SPORA T network."""
import argparse,sys
from pathlib import Path
from types import FunctionType
from time import perf_counter_ns
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'localize_1204'))
from intervene import net,prior,archive,guard,load,OPTIONS,fingerprint,close,token,digest

ARMS=('native','tied','shuffle')
PERM=(17*np.arange(64)+7)%64
assert len(set(PERM))==net.K==64 and np.all(PERM!=np.arange(64))


def stop():
    guard()
    if any((d/'STOP').exists() for d in (HERE,HERE/'evidence',HERE.parent/'position_1205')):raise SystemExit('STOP')


def writer(p,arm):
    out=dict(p)
    for layer in ('m2.','m4.'):
        if arm=='tied':out[layer+'key']=p[layer+'q']
        if arm=='shuffle':out[layer+'key']=np.ascontiguousarray(p[layer+'q'][:,PERM])
        out[layer+'key'].flags.writeable=False
    expected=set() if arm=='native' else {'m2.key','m4.key'}
    assert {k for k in p if out[k] is not p[k]}==expected
    return out


def observed(p,batch,state,mode):
    # Private globals. Re-evaluate the query expression on the same input,
    # preserving native tensor shape and the complete original memory call.
    seen={}
    def tap(x,params,i,n,s,end,*args):
        assert i in (2,4) and i not in seen and np.all(end==2)
        q=net.direction(net.norm(x)@params[f'm{i}.q'])*1.6
        seen[i]=q.v[:,-1].reshape(n,s,net.K).copy()
        return net.memory(x,params,i,n,s,end,*args)
    f=net.forward
    run=FunctionType(f.__code__,dict(f.__globals__,memory=tap),f.__name__,f.__defaults__,f.__closure__)
    run.__kwdefaults__=f.__kwdefaults__
    result=run(p,batch,state=state,mode=mode,tick=stop)
    assert set(seen)=={2,4} and all(np.isfinite(v).all() for v in (*seen.values(),result['scores']))
    return result,seen


def read(p,state,x):
    z=np.zeros(x.shape[:2],int)
    r,q=observed(p,(x,z,z+1,z,0,OPTIONS),state,'off')
    assert fingerprint(r['state'])==fingerprint(state)
    return r['scores'],q


def block(p,w,arm,cue,first,archive_rows):
    starts=[(j,y) for j in (first,first+1) for y in range(4)]
    state=net.start(p,8);clean=fingerprint(state);updated={};check={}
    try:
        x=np.array([[token(j,cue)] for j,y in starts]);z=np.zeros((8,1),int)
        tests=np.array([[token(j,cue),token(j^8,cue),token(j^2,cue),*prior.OLD] for j,y in starts])
        guess=net.forward(p,(x,z,z+1,z,0,OPTIONS),state=state,mode='off',tick=stop)['scores'][:,0]
        before,q0=read(p,state,tests)
        assert clean==fingerprint(state)
        labels=np.array([[y+1] for j,y in starts]);batch=(x,z+1,labels,z+1,1,OPTIONS)
        r,write_q=observed(w,batch,state,'exact');updated=r['state'];mark=fingerprint(updated)
        direct=net.forward(w,batch,state=state,mode='exact',tick=stop);check=direct['state']
        assert fingerprint(check)==mark and r['scores'].tobytes()==direct['scores'].tobytes()
        assert all(not np.shares_memory(v,state[k]) for k,v in updated.items())
        after,q1=read(p,updated,tests)
        assert mark==fingerprint(updated) and clean==fingerprint(state)
        assert np.max(np.abs(q0[2]-q1[2]))<=1.e-4
        rows=[];error=gap=0.
        for i,(j,y) in enumerate(starts):
            s=token(j,cue);ref=archive_rows[s,y];ini=digest(state,i);end=digest(updated,i)
            assert ini==ref['initial']!=end and tests[i].tolist()==ref['queries']
            error=max(error,close(guess[i],ref['prediction']),close(before[i],ref['frozen']))
            if arm=='native':
                assert end==ref['updated'];error=max(error,close(after[i],ref['after']))
            vectors={}
            for layer in (2,4):
                keys=r['keys'][f'm{layer}.'][:,0];k=keys[i];q=write_q[layer][i,0]
                gap=max(gap,float(np.max(np.abs(k-keys[i-i%4]))))
                if arm!='native':gap=max(gap,float(np.max(np.abs(k-(q if arm=='tied' else q[PERM])))))
                assert gap<=1.e-4
                vectors[str(layer)]=dict(key=k.tolist(),atWrite=q.tolist(),pre=q0[layer][i,1:3].tolist(),post=q1[layer][i,1:3].tolist())
            rows.append(dict(question=s,receipt=y,initial=ini,updated=end,prediction=guess[i].tolist(),queries=tests[i].tolist(),
                             before=before[i].tolist(),after=after[i].tolist(),vectors=vectors))
        return rows,error,gap,sum(v.nbytes for v in updated.values())//8
    finally:
        for group in (state,updated,check):
            for a in group.values():a.fill(0)


def probe(out,checkpoint,seed,method,cue,arm):
    stop();clock=perf_counter_ns();(p,m,v),meta=load(checkpoint,seed,method,96);del m,v
    key=f'{seed}-{method}-c{cue}';ref=archive(key,'trace.json.gz')
    assert meta==archive(f'{seed}-{method}-s96','train.json') and meta['finish'][0]==ref['shared']==fingerprint(p)
    for a in p.values():a.flags.writeable=False
    w=writer(p,arm);signature=fingerprint(w)
    diffs={str(i):float(np.linalg.norm(p[f'm{i}.key']-p[f'm{i}.q'])/np.linalg.norm(p[f'm{i}.q'])) for i in (2,4)}
    old={(tuple(r['question']),r['receipt']):r for b in ref['batches'] for r in b['rows']};assert len(old)==64
    rows=[];errors=[];gaps=[];elapsed=[]
    for first in range(0,16,2):
        stop();start=perf_counter_ns();batch,err,gap,size=block(p,w,arm,cue,first,old)
        elapsed.append(perf_counter_ns()-start);rows.extend(batch);errors.append(err);gaps.append(gap)
    assert fingerprint(p)==ref['shared'] and signature==fingerprint(w) and len(rows)==64
    stop();out.mkdir(parents=True,exist_ok=False)
    prior.dump(out/'trace.json.gz',dict(key=key,arm=arm,shared=ref['shared'],writer=signature,relative=diffs,
               rows=rows,errors=errors,gaps=gaps,bytes=size))
    prior.dump(out/'time.json',dict(ns=perf_counter_ns()-clock,blocks=elapsed))
    print(key,arm,'max errors',max(errors),max(gaps),flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('out',type=Path);a.add_argument('checkpoint',type=Path)
    a.add_argument('seed',type=int,choices=(282000,283000));a.add_argument('method',choices=('full','exclude'))
    a.add_argument('cue',type=int,choices=(34,35));a.add_argument('arm',choices=ARMS)
    probe(**vars(a.parse_args()))
