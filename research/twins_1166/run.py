"""Paired worlds. Only the randomly selected historical measurements can distinguish them."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import gzip
import hashlib
import importlib.util
import json
import time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREV=HERE.parent/'coupling_1165'
spec=importlib.util.spec_from_file_location('coupled',PREV/'run.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
old=prev.old
METHODS=('majority','discount','recent','online','mixed','history','replay')
DIRECTIONS=('majority_first','minority_first')


def make(seed,minority_first):
    rng=np.random.default_rng(seed)
    init=rng.integers(2,size=4)
    flips=(rng.random((24,4))<.15).astype(int)
    majority=np.bitwise_xor.accumulate(np.vstack([init,flips]),axis=0)[1:]
    divided=rng.random((24,4))<.6
    odd=rng.integers(3,size=(24,4))
    votes=majority[...,None]^(divided[...,None] & (odd[...,None]==np.arange(3)))
    error=rng.random((24,4))>=np.where(divided,.9,.95)
    normal=majority^error^(divided & minority_first)
    switched=normal.copy()
    switched[12:]^=divided[12:]
    q=rng.integers(4,size=24)
    split=rng.random(8)<.6
    outlier=rng.integers(3,size=8)
    wrong=(rng.random(8)>=np.where(split,.9,.95))^(minority_first & split)
    bad=(wrong[:,None]^(split[:,None] & (outlier[:,None]==np.arange(3)))).sum(0)
    return init,votes,q,bad,normal,switched


def predict(init,votes,q,bad,obs,params):
    data=(init,votes,q,obs,bad)
    x,h,ev,notes,_,_=prev.features(data)
    preds={m:prev.neural(x if m=='mixed' else h,params[m],init) for m in ('mixed','history')}
    preds['replay']=old.run(data,3,params['original'])[0]['replay']
    majority=(votes.sum(-1)>=2).astype(int)
    split=(votes.min(-1)!=votes.max(-1))
    preds['majority']=majority
    preds['discount']=np.where(abs(ev[...,0])<1e-10,majority,ev[...,0]>0).astype(int)
    n=len(init)
    memory=np.zeros((n,5),dtype=int)
    theta=np.zeros(n)
    recent=[]
    online=[]
    states=[]
    for t in range(24):
        j=t-3
        if j>=0:
            addr=q[:,j]
            active=np.flatnonzero(split[np.arange(n),j,addr])
            label=(majority[active,j,addr[active]]==obs[active,j]).astype(int)
            memory[active,:-1]=memory[active,1:].copy()
            memory[active,-1]=2*label-1
            theta[active]+=2*(label-1/(1+np.exp(-theta[active])))
        recent.append(majority[:,t]^(split[:,t] & (memory.sum(1)<0)[:,None]))
        online.append(majority[:,t]^(split[:,t] & (theta<0)[:,None]))
        states.append(np.column_stack((memory,theta)))
    preds['recent']=np.stack(recent,1)
    preds['online']=np.stack(online,1)
    return preds,notes,np.stack(states,1)


def main(dest,pilot):
    old.guard()
    dest.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    prior=json.loads((PREV/'results/report.json').read_bytes())
    assert prev.sha(PREV/'run.py')==prior['sources']['research/coupling_1165/run.py']
    assert prev.sha(prev.PREV/'run.py')==prior['sources']['research/delay_1164/run.py']
    params={m:[np.array(v) for v in p] for m,p in prior['weights'].items()}
    seeds=[116600] if pilot else list(range(116601,116697))
    idx=np.arange(len(seeds))[:,None]
    scores={}
    diagnostic={}
    with (dest/'events.jsonl.gz').open('xb') as stream,gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as f:
        for direction in DIRECTIONS:
            old.guard()
            init,votes,q,bad,stable,change=(np.stack(k) for k in zip(*(make(s,direction=='minority_first') for s in seeds)))
            assert np.array_equal(stable[:,:12],change[:,:12])
            conflict=stable!=change
            assert np.array_equal(conflict[:,12:],votes[:,12:].min(3)!=votes[:,12:].max(3))
            recordings=[]
            for title,y in [('keep',stable),('flip',change)]:
                observed=y[idx,np.arange(24),q]
                preds,notes,states=predict(init,votes,q,bad,observed,params)
                assert (np.count_nonzero(notes,axis=(1,2))==21).all()
                recordings.append((preds,notes,states))
                for m in METHODS:
                    a=old.metrics(init,y,preds[m])
                    scores[direction+'/'+title+'/'+m]=np.column_stack((a,a[:,1]-a[:,2]))
            keep,flip=recordings
            can_see=np.logical_or.accumulate((keep[1]!=flip[1]).any(-1),axis=1)
            assert not can_see[:,:15].any()
            hidden=conflict & ~can_see[...,None]
            for m in METHODS:
                a,b=keep[0][m],flip[0][m]
                assert np.array_equal(a[~can_see],b[~can_see])
                assert int((((a!=stable).astype(int)+(b!=change))*hidden).sum())==int(hidden.sum())
                key=direction+'/flip/'+m
                stale=(a[:,15:]!=change[:,15:]).sum(axis=(1,2))
                scores[direction+'/stale/'+m]=stale[:,None]
                improved=(a!=change)&(b==change)
                harmed=(a==change)&(b!=change)
                assert np.array_equal(stale-scores[key][:,7],(improved[:,15:].sum((1,2))-harmed[:,15:].sum((1,2))))
                diagnostic[direction+'/'+m]=dict(corrected=int(improved.sum()),harmed=int(harmed.sum()),
                    invisible=int(hidden.sum()),visible=int((conflict & can_see[...,None]).sum()),
                    both_right=int(((a==stable)&(b==change)&conflict).sum()))
            for i,s in enumerate(seeds):
                traces=[]
                for pred,notes,states in recordings:
                    traces.append(dict(pred={m:pred[m][i].tolist() for m in METHODS},notes=notes[i].tolist(),memory=states[i].tolist()))
                f.write(old.encode(dict(seed=s,direction=direction,initial=init[i].tolist(),votes=votes[i].tolist(),q=q[i].tolist(),
                    bad=bad[i].tolist(),stable=stable[i].tolist(),change=change[i].tolist(),keep=traces[0],flip=traces[1]))+b'\n')
    sample=np.random.default_rng(1166).integers(len(seeds),size=(5000,len(seeds)))
    tests={}
    passed=True
    for direction in DIRECTIONS:
        for m in ('history','mixed','recent','online','discount','replay'):
            actual=scores[direction+'/flip/'+m][:,7]
            for label,base in [('stale',scores[direction+'/stale/'+m][:,0]),('recent',scores[direction+'/flip/recent'][:,7])]:
                delta=actual-base
                ci=np.quantile(delta[sample].mean(axis=1),[.025,.975]).tolist()
                tests[direction+'/'+m+'/'+label]=dict(delta=int(delta.sum()),ci=ci,wins=int((delta<0).sum()),ties=int((delta==0).sum()))
                if m=='history':passed &= bool(delta.sum()<0 and ci[1]<0)
        passed &= bool(scores[direction+'/keep/history'][:,7].sum()<=scores[direction+'/keep/recent'][:,7].sum())
    files=[Path(__file__),HERE/'PLAN.md',HERE/'audit.py',PREV/'results/report.json',PREV/'run.py',prev.PREV/'run.py']
    old.dump(dest/'report.json',dict(seeds=seeds,passed=passed if not pilot else None,diagnostic=diagnostic,
        columns=prior['columns']+['last9'],scores={k:v.tolist() for k,v in scores.items()},totals={k:v.sum(0).tolist() for k,v in scores.items()},
        tests=tests,seconds=time.perf_counter()-start,sources={p.relative_to(ROOT).as_posix():prev.sha(p) for p in files},numpy=np.__version__))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args()
    main(args.dest,args.pilot)
