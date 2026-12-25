"""Python 3.11 / NumPy, offline. Use a new output directory, without -O."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CORE=ROOT/'core/journey'
if not CORE.exists():
    CORE=ROOT/'github_core/core/journey'
sys.path.insert(0,str(CORE))
from person import Backbone, Person, public_seed, digest, encode

T=24
METHODS=('overwrite','current','filter','replay','learned')
CASES=('instant','delay','stable','independent','fast')


def guard():
    paths=[HERE,ROOT,HERE.parent,Path.cwd()]
    if 'SPORA_LEAD' in os.environ:
        lead=Path(os.environ['SPORA_LEAD'])
        paths.extend([lead,lead/'research',lead/'research'/HERE.name,lead.parents[2]])
    if any((p/'STOP').exists() for p in paths):
        raise RuntimeError('STOP')


def dump(file,data):
    with file.open('xb') as stream:
        stream.write(encode(data)+b'\n')


def world(seed,case):
    rng=np.random.default_rng(seed)
    initial=rng.integers(2,size=4)
    flips=rng.random((T,4)) < (.45 if case=='fast' else .15)
    truth=np.bitwise_xor.accumulate(np.vstack([initial,flips.astype(int)]),axis=0)[1:]
    perm=rng.permutation(3)
    noise=rng.random((T+2,4,3))
    errors=noise >= [.95,.60,.60]
    if case!='independent':
        errors[:,:,2]=errors[:,:,1]
    cut=12
    if case=='train':
        cut=T if seed%2 else int(np.random.default_rng(90000+seed).integers(6,19))
    if case!='stable':
        errors[cut+2:,:,:2]=errors[cut+2:,:,:2][:,:,::-1].copy()
    errors=errors[:,:,perm]
    calibration=errors[:2].sum(axis=(0,1))
    replies=truth[:,:,None]^errors[2:].astype(int)
    query=rng.integers(4,size=T)
    observed=truth[np.arange(T),query]
    return (initial,replies,query,observed,calibration),truth


def stack(seeds,case):
    pairs=[world(i,case) for i in seeds]
    return tuple(np.stack(x) for x in zip(*(v for v,_ in pairs))),np.stack([y for _,y in pairs])


def inputs(data,delay):
    # This function receives only the public stream and the selected disclosures.
    initial,replies,q,observed,bad=data
    n=len(q)
    good=8.-bad
    bad=bad.astype(float)
    idx=np.arange(n)
    history=[]
    features=[]
    evidence=[]
    verified=[]
    rates=[]
    for t in range(T):
        j=t-delay
        note=np.zeros((n,4))
        if j>=0:
            note[idx,q[:,j]]=2*observed[:,j]-1
            correct=replies[idx,j,q[:,j]]==observed[:,j,None]
            good=.8*good+correct
            bad=.8*bad+(~correct)
        w=(good+1)/(good+bad+2)
        rates.append(w.copy())
        votes=replies[:,t]*2.-1
        order=np.argsort(-w,axis=1,kind='stable')[:,None,:]
        ordered=np.take_along_axis(votes,order,axis=2)
        confidence=np.broadcast_to(np.take_along_axis(w[:,None,:],order,axis=2),votes.shape)
        signed=(votes*w[:,None,:]).sum(2)
        odds=(votes*np.log(w/(1-w))[:,None,:]).sum(2)
        evidence.append(np.stack((signed,odds),axis=-1))
        verified.append(note)
        history.append(np.concatenate([ordered,ordered*confidence,confidence],axis=2))
        pieces=[history[t-k] if k<=t else np.zeros_like(history[0]) for k in range(4)]
        pieces.extend([note[:,:,None],(2*initial[:,:,None]-1)*(.7**(t+1))])
        features.append(np.concatenate(pieces,axis=2))
    return tuple(np.stack(v,axis=1) for v in (features,evidence,verified,rates))


def fit():
    data,_=stack(range(51000,51128),'train')
    x=inputs(data,3)[0]
    # Supervision is revealed offline only for the queried address at each time.
    q,y=data[2:4]
    x=x[np.arange(len(q))[:,None],np.arange(T),q].reshape(-1,x.shape[-1])
    y=y.reshape(-1,1)
    rng=np.random.default_rng(1164)
    params=[rng.normal(0,.15,(x.shape[1],16)),np.zeros(16),rng.normal(0,.15,(16,1)),np.zeros(1)]
    m=[np.zeros_like(p) for p in params]
    v=[p.copy() for p in m]
    for step in range(1,601):
        if step%50==0:guard()
        i=rng.integers(len(y),size=128)
        a,b,c,d=params
        hidden=np.tanh(x[i]@a+b)
        err=(1/(1+np.exp(-(hidden@c+d)))-y[i])/len(i)
        grad=(err@c.T)*(1-hidden**2)
        grads=[x[i].T@grad+.001*a,grad.sum(0),hidden.T@err+.001*c,err.sum(0)]
        for k,g in enumerate(grads):
            m[k]=.9*m[k]+.1*g
            v[k]=.999*v[k]+.001*g*g
            params[k]-=.008*m[k]/(1-.9**step)/(np.sqrt(v[k]/(1-.999**step))+1.e-8)
    return params


def advance(p,log_odds):
    prior=.15+.7*p
    return 1/(1+np.exp(-(np.log(prior/(1-prior))+log_odds)))


def run(data,delay,params):
    x,e,notes,rates=inputs(data,delay)
    initial=data[0]
    a,b,c,d=params
    logits=(np.tanh(x@a+b)@c+d)[...,0]
    decisions={}
    for method in METHODS:
        last=initial.copy()
        state=initial.astype(float)
        trace=[]
        for t in range(T):
            note=notes[:,t]
            if method in ('filter','replay'):
                state=advance(state,e[:,t,:,1])
                if method=='replay' and t>=delay and delay:
                    replay=(note>0).astype(float)
                    for j in range(t-delay+1,t+1):
                        replay=advance(replay,e[:,j,:,1])
                    state=np.where(note!=0,replay,state)
                if delay==0:
                    state=np.where(note!=0,note>0,state)
                score=state-.5
            elif method=='learned':
                score=logits[:,t]
            else:
                score=e[:,t,:,0]
            pred=np.where(abs(score)<1e-10,last,score>0).astype(int)
            if method=='overwrite' or delay==0:
                pred=np.where(note!=0,note>0,pred).astype(int)
            trace.append(pred)
            last=pred
        decisions[method]=np.stack(trace,axis=1)
    return decisions,notes,rates,logits


def metrics(initial,truth,pred):
    previous=np.concatenate([initial[:,None,:],pred[:,:-1]],axis=1)
    prior_truth=np.concatenate([initial[:,None,:],truth[:,:-1]],axis=1)
    wrong=(pred!=truth)
    adopted=wrong & (pred!=previous)
    missed=wrong & (pred==previous)
    damage=wrong & (previous==prior_truth) & (truth==prior_truth)
    assert np.array_equal(wrong,adopted|missed)
    return np.stack([wrong.sum((1,2)),wrong[:,12:].sum((1,2)),wrong[:,12:15].sum((1,2)),
                     adopted[:,12:].sum((1,2)),missed[:,12:].sum((1,2)),damage.sum((1,2)),
                     wrong[:,-1].sum(1)],axis=1)


def integrate(seed,initial,decisions):
    base=Backbone(public_seed(seed))
    person=Person('core',seed,base)
    keys=[3,15,37,61,72,79,88,93]
    anchors=[2,3,2,3]
    person.lesson(keys,initial.tolist()+anchors)
    trace=[]
    for t in range(-1,T):
        guard()
        old=person.directions(keys).tolist()
        target=initial.tolist() if t<0 else decisions[t].tolist()
        change=[i for i in range(4) if old[i]!=target[i]] if t>=0 else []
        before=person.places.copy()
        if change:
            person.lesson([keys[i] for i in change],[target[i] for i in change])
        current=person.directions(keys).tolist()
        changed=np.flatnonzero((before!=person.places).any(axis=1)).tolist()
        assert set(changed)<=set(keys[i] for i in change)
        state=person.state()
        trace.append(dict(step=t,expected=target+anchors,read=current,requested=change,changed=changed,
                          state=state,sha=digest(state),mismatch=sum(a!=b for a,b in zip(current,target+anchors))))
    return dict(seed=seed,keys=keys,trace=trace,base_bytes=base.size+base.index_size,
                personal_bytes=person.gate.nbytes+person.places.nbytes)


def main(dest,pilot):
    guard()
    dest.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    params=fit()
    train=time.perf_counter()-start
    seeds=[116400] if pilot else list(range(116401,116449))
    scores={}
    with (dest/'events.jsonl.gz').open('xb') as stream,gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as f:
        for case in CASES:
            guard()
            delay=0 if case=='instant' else 3
            data,y=stack(seeds,case)
            initial,answers,q,observations,bad=data
            if case=='instant':reference=data,y
            if case=='delay':assert all(np.array_equal(v,w) for v,w in zip(data,reference[0])) and np.array_equal(y,reference[1])
            if case=='stable':assert np.array_equal(answers[:,:12],reference[0][1][:,:12])
            pred,notes,rates,logits=run(data,delay,params)
            assert np.all((notes!=0).sum((1,2))==T-delay)
            # Change all disclosures at or after a cut, leaving the visible reply stream untouched.
            for cut in (0,9,12,21):
                alt=observations.copy()
                alt[:,cut:]=1-alt[:,cut:]
                other=run((initial,answers,q,alt,bad),delay,params)[0]
                for method in METHODS:
                    assert np.array_equal(other[method][:,:cut+delay],pred[method][:,:cut+delay])
            for method,v in pred.items():
                scores[case+'/'+method]=metrics(initial,y,v)
            if case=='delay':
                core=integrate(seeds[0],initial[0],pred['learned'][0])
                dump(dest/'core.json',core)
            for i,seed in enumerate(seeds):
                obj=dict(case=case,seed=seed,initial=initial[i].tolist(),truth=y[i].tolist(),answers=answers[i].tolist(),
                         queries=q[i].tolist(),calibration_errors=bad[i].tolist(),disclosures=notes[i].tolist(),
                         reliability=rates[i].tolist(),logits=logits[i].tolist(),decisions={k:v[i].tolist() for k,v in pred.items()})
                f.write(encode(obj)+b'\n')
    sample=np.random.default_rng(1164).integers(len(seeds),size=(5000,len(seeds)))
    comparisons={}
    passed=True
    for baseline in ('current','replay'):
        diff=scores['delay/learned']-scores['delay/'+baseline]
        ci=np.quantile(diff[:,1][sample].mean(1),[.025,.975])
        comparisons[baseline]=dict(delta=diff.sum(0).tolist(),ci=ci.tolist(),wins=int((diff[:,1]<0).sum()),ties=int((diff[:,1]==0).sum()))
        passed &= bool(ci[1]<0 and diff[:,1].sum()<0 and (diff[:,2:5].sum(0)<=0).all())
    for c in ('stable','independent','fast'):
        passed &= bool(scores[c+'/learned'][:,0].sum()<=scores[c+'/replay'][:,0].sum())
    sources=[Path(__file__),HERE/'PLAN.md',*[p for p in CORE.glob('*.py') if p.name!='stage.py']]
    dump(dest/'report.json',dict(seeds=seeds,columns=['all','late','early','wrong_write','missed_update','damage','end'],
        scores={k:v.tolist() for k,v in scores.items()},totals={k:v.sum(0).tolist() for k,v in scores.items()},
        comparisons=comparisons,passed=passed if not pilot else None,weights=[p.tolist() for p in params],
        parameter_bytes=sum(p.nbytes for p in params),core_mismatch=sum(r['mismatch'] for r in core['trace']),
        core_rows=sum(len(r['changed']) for r in core['trace']),train_seconds=train,seconds=time.perf_counter()-start,
        python=sys.version.split()[0],numpy=np.__version__,source={p.name:hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sources}))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args()
    main(args.dest,args.pilot)
