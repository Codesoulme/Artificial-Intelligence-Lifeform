"""Compare source dependence holding the public calibration, queries and facts fixed."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREV=HERE.parent/'delay_1164'
spec=importlib.util.spec_from_file_location('delay1164',PREV/'run.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
CASES=('shared','independent','half','release','join','heterogeneous')
METHODS=('original','mixed','history','replay','multirate')


def scene(seed,case,training=False):
    rng=np.random.default_rng(seed)
    init=rng.integers(2,size=4)
    rates=np.full(4,.15)
    if case=='heterogeneous':
        rates=np.random.default_rng(seed+400000).permutation([.02,.09,.25,.45])
    changes=rng.random((24,4))<rates
    y=np.bitwise_xor.accumulate(np.vstack([init,changes.astype(int)]),axis=0)[1:]
    perm=rng.permutation(3)
    noise=rng.random((26,4,3))
    err=noise >= [.95,.6,.6]
    i=np.arange(24)[:,None]
    masks={'shared':True,'independent':False,'release':i<12,'join':i>=12,
           'heterogeneous':i<12,'half':np.random.default_rng(seed+300000).random((24,4))<.5}
    err[2:,:,2]=np.where(masks[case],err[2:,:,1],err[2:,:,2])
    cut=12
    if training:
        cut=24 if seed%2 else int(np.random.default_rng(90000+seed).integers(6,19))
    err[cut+2:,:,:2]=err[cut+2:,:,:2][:,:,::-1].copy()
    err=err[:,:,perm]
    replies=y[:,:,None]^err[2:].astype(int)
    q=rng.integers(4,size=24)
    return (init,replies,q,y[np.arange(24),q],err[:2].sum(axis=(0,1))),y,rates


def batch(seeds,case):
    values=[scene(s,case if case else ('shared' if s%4<2 else 'independent'),case is None) for s in seeds]
    return tuple(np.stack(v) for v in zip(*(d for d,_,_ in values))),np.stack([y for _,y,_ in values]),np.stack([r for _,_,r in values])


def features(data):
    x,e,notes,w=old.inputs(data,3)
    # One feature per source, agreement of the other two on earlier reports only.
    votes=data[1]
    agreement=(np.roll(votes,1,axis=3)==np.roll(votes,-1,axis=3)).mean(2)
    past=np.full_like(agreement,.5)
    for t in range(1,24):
        past[:,t]=agreement[:,max(t-4,0):t].mean(1)
    ordered=np.take_along_axis(past,np.argsort(-w,axis=-1,kind='stable'),axis=2)
    return x,np.concatenate([x,x[...,:3]*(2*ordered[:,:,None,:]-1)],axis=-1),e,notes,w,past


def fit(x,q,y):
    x=x[np.arange(len(q))[:,None],np.arange(24),q].reshape(-1,x.shape[-1])
    y=y.reshape(-1,1)
    rng=np.random.default_rng(1164)
    first=rng.normal(0,.15,(38,16))
    first=np.vstack([first,np.zeros((x.shape[-1]-38,16))])
    params=[first,np.zeros(16),rng.normal(0,.15,(16,1)),np.zeros(1)]
    m=[np.zeros_like(p) for p in params]
    v=[p.copy() for p in m]
    for step in range(1,601):
        if step%100==0:old.guard()
        i=rng.integers(len(y),size=128)
        a,b,c,d=params
        h=np.tanh(x[i]@a+b)
        err=(1/(1+np.exp(-(h@c+d)))-y[i])/len(i)
        grad=(err@c.T)*(1-h**2)
        for k,g in enumerate((x[i].T@grad+.001*a,grad.sum(0),h.T@err+.001*c,err.sum(0))):
            m[k]=.9*m[k]+.1*g
            v[k]=.999*v[k]+.001*g*g
            params[k]-=.008*m[k]/(1-.9**step)/(np.sqrt(v[k]/(1-.999**step))+1.e-8)
    return params


def neural(x,params,initial):
    a,b,c,d=params
    z=(np.tanh(x@a+b)@c+d)[...,0]
    out=(z>0).astype(int)
    for t in range(24):
        out[:,t]=np.where(abs(z[:,t])<1e-10,initial if not t else out[:,t-1],out[:,t])
    return out


def multirate(init,odds,notes):
    # Mixture likelihoods use replies only. Recompute after late observations
    # with a point constraint at the measured step; keep historical odds fixed.
    speeds=np.array([.01,.08,.15,.30,.46])
    p=np.broadcast_to(init[...,None],(*init.shape,len(speeds))).copy().astype(float)
    mass=np.ones_like(p)/len(speeds)
    estimates=[]
    preds=[]
    for t in range(24):
        p[:]=init[...,None]
        mass.fill(1/len(speeds))
        for j in range(t+1):
            prior=speeds+(1-2*speeds)*p
            like=1/(1+np.exp(-odds[:,j,:,None]))
            yes=prior*like
            no=(1-prior)*(1-like)
            if j+3<=t:
                tag=notes[:,j+3,:,None]
                yes=np.where(tag<0,0,yes)
                no=np.where(tag>0,0,no)
            mass*=yes+no
            mass/=mass.sum(-1,keepdims=True)
            p=yes/(yes+no)
        estimates.append((mass*speeds).sum(-1))
        preds.append(((mass*p).sum(-1)>.5).astype(int))
    return np.stack(preds,1),np.stack(estimates,1)


def evaluate(data,params):
    x,h,e,n,w,past=features(data)
    oldpred=old.run(data,3,params['original'])[0]
    decisions={m:neural(h if m=='history' else x,p,data[0]) for m,p in params.items()}
    assert np.array_equal(oldpred['learned'],decisions['original'])
    decisions['replay']=oldpred['replay']
    decisions['multirate'],speed=multirate(data[0],e[:,:,:,1],n)
    return decisions,speed,past,n


def probe(data,params):
    # Alter one current ballot only, at step 13 for address zero, with matched history.
    counter={m:[] for m in params}
    t=12
    for s in range(3):
        for v in range(2):
            replies=data[1].copy()
            replies[:,t,0]=1-v
            replies[:,t,0,s]=v
            x,h,*_=features((data[0],replies,*data[2:]))
            for m,p in params.items():
                counter[m].append((neural(h if m=='history' else x,p,data[0])[:,t,0]==v).astype(int).tolist())
    return counter


def main(dest,pilot):
    old.guard()
    dest.mkdir(parents=True,exist_ok=False)
    original=json.loads((PREV/'results/report.json').read_bytes())
    assert original['source']['run.py']==sha(PREV/'run.py')
    params={'original':[np.array(z) for z in original['weights']]}
    train,_,_=batch(range(51000,51128),None)
    start=time.perf_counter()
    x,h,*_=features(train)
    for m,feats in [('mixed',x),('history',h)]:params[m]=fit(feats,train[2],train[3])
    cost=time.perf_counter()-start
    seeds=[116500] if pilot else list(range(116501,116565))
    scores={}
    ballot={}
    probes={}
    speed_report={}
    with (dest/'events.jsonl.gz').open('xb') as stream,gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as f:
        for case in CASES:
            old.guard()
            data,y,rates=batch(seeds,case)
            init,answers,q,obs,bad=data
            if case=='shared':ref=data,y
            assert all(np.array_equal(data[k],ref[0][k]) for k in (0,2,4))
            if case!='heterogeneous':
                assert np.array_equal(y,ref[1]) and np.array_equal(obs,ref[0][3])
                assert ((answers!=ref[0][1]).sum(-1)<=1).all()
            if case=='independent':ind=answers
            if case in ('release','join'):
                before,after=(ref[0][1],ind) if case=='release' else (ind,ref[0][1])
                assert np.array_equal(answers,np.concatenate([before[:,:12],after[:,12:]],1))
            pred,speed,past,notes=evaluate(data,params)
            if case in ('independent','shared'):probes[case]=probe(data,params)
            if case=='release':
                core=old.integrate(seeds[0],init[0],pred['history'][0])
                old.dump(dest/'core.json',core)
            if case=='heterogeneous':
                speed_report={str(r):float(speed[:,-1][rates==r].mean()) for r in np.unique(rates)}
            for cut in (4,12,21):
                altered=obs.copy()
                altered[:,cut:]=1-altered[:,cut:]
                replies=answers.copy()
                replies[:,cut+3:]=1-replies[:,cut+3:]
                other=evaluate((init,replies,q,altered,bad),params)[0]
                for m in METHODS:assert np.array_equal(pred[m][:,:cut+3],other[m][:,:cut+3])
            count=answers.sum(-1)
            split=(count==1)|(count==2)
            minority=(count==1).astype(int)
            ballot[case]={'split':int(split.sum()),'correct':int(((minority==y)&split).sum())}
            for m,v in pred.items():
                scores[case+'/'+m]=old.metrics(init,y,v)
                ballot[case][m]=int(((minority==v)&split).sum())
            for i,seed in enumerate(seeds):
                row=dict(seed=seed,case=case,initial=init[i].tolist(),votes=answers[i].tolist(),truth=y[i].tolist(),
                         q=q[i].tolist(),bad=bad[i].tolist(),notes=notes[i].tolist(),agreement=past[i].tolist(),
                         rates=rates[i].tolist(),estimated=speed[i].tolist(),pred={k:v[i].tolist() for k,v in pred.items()})
                f.write(old.encode(row)+b'\n')
    sample=np.random.default_rng(1165).integers(len(seeds),size=(5000,len(seeds)))
    comp={}
    passed=True
    for c in ('release','join'):
        delta=(scores[c+'/history']-scores[c+'/mixed'])[:,1]
        ci=np.quantile(delta[sample].mean(1),[.025,.975]).tolist()
        comp[c]=dict(delta=int(delta.sum()),ci=ci,wins=int((delta<0).sum()),ties=int((delta==0).sum()))
        passed &= bool(delta.sum()<0 and ci[1]<0)
    for c in ('shared','independent','half','heterogeneous'):
        for m in ('mixed','multirate'):passed &= bool(scores[c+'/history'][:,0].sum()<=scores[c+'/'+m][:,0].sum())
    files=[Path(__file__),HERE/'audit.py',HERE/'PLAN.md',PREV/'run.py',PREV/'results/report.json']
    for p in old.CORE.glob('*.py'):
        if p.name!='stage.py':assert sha(p)==original['source'][p.name]
    old.dump(dest/'report.json',dict(seeds=seeds,passed=passed if not pilot else None,comparisons=comp,
        columns=original['columns'],scores={k:v.tolist() for k,v in scores.items()},totals={k:v.sum(0).tolist() for k,v in scores.items()},
        split=ballot,probe=probes,estimate=speed_report,weights={k:[p.tolist() for p in v] for k,v in params.items()},
        train_seconds=cost,core_mismatch=sum(r['mismatch'] for r in core['trace']),core_rows=sum(len(r['changed']) for r in core['trace']),
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in files},numpy=np.__version__))


def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args()
    main(args.dest,args.pilot)
