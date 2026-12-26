"""T1204. Read-only layer interventions on counterfactual T1203b experiences."""
import argparse
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import numpy as np

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'exclusion_1203'
sys.path.insert(0,str(PREV))
from fit import prior,net,OPTIONS,load,fingerprint,stop as parent_guard


def guard():
    parent_guard()
    if any((d/'STOP').exists() for d in (HERE,HERE/'evidence',PREV/'results')):raise SystemExit('STOP')


def archive(key,file):
    path=PREV/'results';raw=(path/key/file).read_bytes()
    if file.endswith('json'):raw=raw.replace(b'\r\n',b'\n')
    assert sha256(raw).hexdigest()==json.loads((path/'records.json').read_bytes())[key+'/'+file]
    return json.loads(gzip.decompress(raw) if file.endswith('.gz') else raw)


def token(j,cue):return (16+j//4,24+j%4,cue)


def read(p,tokens,state):
    z=np.zeros(tokens.shape[:2],int)
    result=net.forward(p,(tokens,z,z+1,z,0,OPTIONS),state=state,mode='off',tick=guard)
    assert fingerprint(result['state'])==fingerprint(state)
    assert np.isfinite(result['scores']).all()
    return result['scores'][:,0]


def write(p,tokens,labels,state,enabled=True):
    flags=np.ones(tokens.shape[:2],int)
    result=net.forward(p,(tokens,flags,labels,flags*int(enabled),1,OPTIONS),state=state,mode='exact',tick=guard)
    return result['state']


def close(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    assert a.shape==b.shape and np.array_equal(a.argmax(-1),b.argmax(-1))
    err=float(np.max(np.abs(a-b)));assert err<=1e-4,err
    return err


def digest(state,i):return fingerprint({k:v[i:i+1] for k,v in state.items()})


def distance(a,b,layer,i,j):
    total=0.
    for n in (1,2):
        k=f'm{layer}.F{n}'
        delta=a[k][i].astype(np.float64)-b[k][j];total+=float(np.sum(delta*delta))
    return total**.5


def replace(state,donor,layers):
    result={}
    for k,x in state.items():
        assert k[1] in '24' and k[3:] in ('F1','F2','U1','U2')
        result[k]=(donor[k] if k[1] in layers else x).copy()
        assert not np.shares_memory(result[k],x) and not np.shares_memory(result[k],donor[k])
    return result


def block(p,cue,first,arch):
    starts=[first,first^10]
    events=[[(token(j,cue),y) for j in (s,s+1) for y in range(4)] for s in starts]
    zero=net.start(p,8);before=fingerprint(zero);states=[];initials=[];buffers=[zero];checks=[]
    try:
        for batch in events:
            x=np.array([[s] for s,_ in batch]);guess=read(p,x,zero)
            checks.append(close(guess,[arch[s,y]['prediction'] for s,y in batch]))
            labels=np.array([[y+1] for _,y in batch])
            off=write(p,x,labels,zero,False);buffers.append(off);assert fingerprint(off)==before
            state=write(p,x,labels,zero);buffers.append(state);states.append(state)
            assert fingerprint(zero)==before and all(not np.shares_memory(state[k],zero[k]) for k in zero)
            for i,(s,y) in enumerate(batch):
                ref=arch[s,y];assert digest(zero,i)==ref['initial'] and digest(state,i)==ref['updated']
            initials.append(fingerprint(state))
        assert all(not np.shares_memory(states[0][k],states[1][k]) for k in zero)
        rows=[]
        for j in (0,1):
            r,u=states[j],states[1-j]
            targets=[token((starts[j]+i//4)^(2 if cue==34 else 8),cue) for i in range(8)]
            query=np.array([[q] for q in targets]);sources={'0':zero,'R':r,'U':u};values={};marks={}
            for l2 in sources:
                for l4 in sources:
                    guard();combined=replace(sources[l2],sources[l4],'4')
                    try:
                        key=l2+l4;sign=fingerprint(combined)
                        values[key]=read(p,query,combined)
                        assert fingerprint(combined)==sign
                        marks[key]=[digest(combined,i) for i in range(8)]
                    finally:
                        for a in combined.values():a.fill(0)
            swap_errors=[]
            for src,dst,key in ((r,u,'UU'),(u,r,'RR')):
                half=replace(src,dst,'2');swapped=replace(half,dst,'4')
                try:
                    assert fingerprint(swapped)==fingerprint(dst)
                    swap_errors.append(close(read(p,query,swapped),values[key]))
                finally:
                    for a in (*half.values(),*swapped.values()):a.fill(0)
            for i,q in enumerate(targets):
                s,y=events[j][i];other,y2=events[1-j][i];axis=cue-34
                assert y==y2 and s[axis]==q[axis]!=other[axis] and other[1-axis]==q[1-axis]!=s[1-axis]
                for support,k in ((s,'RR'),(other,'UU')):
                    reference=arch[support,y];index=reference['queries'].index(list(q));assert index in (1,2)
                    checks.append(close(values[k][i],reference['after'][index]))
                    checks.append(close(values['00'][i],reference['frozen'][index]))
                    assert marks[k][i]==reference['updated'] and marks['00'][i]==reference['initial']
                metrics={}
                for layer in (2,4):
                    metrics[str(layer)]=dict(content=distance(r,u,layer,i,i),
                        receipt=[[distance(v,v,layer,i,(i//4)*4+h) for h in range(4) if h!=y] for v in (r,u)],
                        written=[distance(v,zero,layer,i,i) for v in (r,u)])
                rows.append(dict(query=q,receipt=y,supports=[s,other],layers=metrics,
                    scores={k:v[i].tolist() for k,v in values.items()},states={k:v[i] for k,v in marks.items()},
                    swap=swap_errors))
        assert before==fingerprint(zero) and initials==list(map(fingerprint,states))
        return rows,max(checks)
    finally:
        for values in buffers:
            for v in values.values():v.fill(0)


def run(dest,checkpoint,seed,method,cue,start):
    guard();begin=perf_counter_ns();(p,m,v),meta=load(checkpoint,seed,method,96);del m,v
    assert meta==archive(f'{seed}-{method}-s96','train.json')
    for a in p.values():a.flags.writeable=False
    key=f'{seed}-{method}-c{cue}';trace=archive(key,'trace.json.gz')
    assert trace['shared']==meta['finish'][0]==fingerprint(p)
    arch={(tuple(r['question']),r['receipt']):r for b in trace['batches'] for r in b['rows']}
    assert len(arch)==64
    rows=[];diff=[]
    for first in (start,start+2):
        results,err=block(p,cue,first,arch);rows.extend(results);diff.append(err)
    assert len(rows)==32 and fingerprint(p)==trace['shared']
    dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'layers.json.gz',dict(key=key,start=start,shared=trace['shared'],rows=rows,errors=diff))
    prior.dump(dest/'time.json',dict(ns=perf_counter_ns()-begin))
    print(key,start,'archive max error',max(diff),flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('dest',type=Path);cli.add_argument('checkpoint',type=Path)
    cli.add_argument('seed',type=int,choices=(282000,283000));cli.add_argument('method',choices=('full','exclude'))
    cli.add_argument('cue',type=int,choices=(34,35));cli.add_argument('start',type=int,choices=(0,4))
    run(**vars(cli.parse_args()))
