"""Offline fitting with only delayed random-world probe results. No test-time labels before delivery."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import gzip
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'coverage_1168'))
import study as prev
from person import Backbone, Person, public_seed, digest, encode

BRANCHES=('keep','split','unanimous','both','return')
METHODS=('counter','latest','single','bayes','gap')
COLUMNS=('window','all','damage','early','before','after','conflicts','immediate','harm','end')
BASE=(1,2,3,3)
TABLES=sorted([a for a in itertools.combinations_with_replacement(range(4),4)
               if all(v>=k for k,v in enumerate(a))],key=lambda a:(sum(abs(x-y) for x,y in zip(a,BASE)),a))
PAIRS=sorted(itertools.product(TABLES,repeat=2),key=lambda pair:(sum(abs(x-y) for a in pair for x,y in zip(a,BASE)),pair))
GRID=list(itertools.product((.01,.03,.06,.12),(.05,.10,.20)))


def guard():
    prev.base.guard()
    for d in (HERE,HERE.parent,ROOT):
        if (d/'STOP').exists():raise RuntimeError('STOP')


def write(p,data):
    with p.open('xb') as f:f.write(encode(data)+b'\n')


def worlds(seeds):
    rows=[]
    for s in seeds:
        if s%32==0:guard()
        w=prev.environment(s)
        cut=w['cut']
        w['truth']['return']=w['truth']['both'][:cut+5]+w['truth']['keep'][cut+5:]
        rows.append(w)
    return rows


def schedule(w,mode):
    choices=[]
    for t,(v,start) in enumerate(zip(w['votes'],w['order'])):
        c=[int(len(set(x))>1) for x in v]
        order=[(start+i)%4 for i in range(4)]
        choices.append(next((i for i in order if c[i]==t%2),start) if mode=='alternate' else start)
    return choices


def ledger(ws,mode,branches):
    q=np.asarray([schedule(w,mode) for w in ws])
    votes=np.asarray([w['votes'] for w in ws])
    kind=(np.ptp(votes,axis=-1)>0).astype(int)
    maj=(votes.sum(-1)>1).astype(int)
    selected=np.arange(len(ws))[:,None],np.arange(24),q
    truth=np.asarray([w['truth'][b] for w,b in zip(ws,branches,strict=True)])
    return q,kind,maj,truth,(kind[selected],(truth[selected]==maj[selected]).astype(int))


def iterate(kinds,answers,tables=None,grid=None):
    # Parallel worlds and hypotheses. A time step reads exactly one matured observation.
    n=len(kinds)
    ix=np.arange(n)
    last=np.full((n,2),-24)
    if tables is not None:
        tables=np.asarray(tables)
        state=np.full((n,2,len(tables)),2,dtype=np.int8)
        strategies=np.arange(len(tables))[None,:]
    else:
        h,noise=np.asarray(grid).T
        state=np.full((n,2,len(grid)),.5)
    for t in range(24):
        j=t-3
        if j>=0:
            c=kinds[:,j]
            y=answers[:,j,None]
            s=state[ix,c]
            gap=j-last[ix,c]
            if tables is not None:
                value=tables[strategies,(gap[:,None]>2).astype(int),np.where(y,s,3-s)]
                state[ix,c]=np.where(y,value,3-value)
            else:
                prior=.5+(s-.5)*(1-2*h)**gap[:,None]
                like=np.where(y,1-noise,noise)
                state[ix,c]=prior*like/(prior*like+(1-prior)*(1-like))
            last[ix,c]=j
        yield state.copy()


def train_error(labels,params,bayes=False):
    kinds,answers=labels
    losses=np.zeros(len(params),dtype=int)
    series=iterate(*labels,grid=params) if bayes else iterate(*labels,tables=params)
    for t,state in enumerate(series):
        chosen=state[np.arange(len(kinds)),kinds[:,t]]
        losses+=((chosen>=(.5 if bayes else 2))!=answers[:,t,None]).sum(0)
    return losses


def fit():
    ws=worlds(range(71000,71512))
    branches=[BRANCHES[i%4] for i in range(len(ws))]
    labels=ledger(ws,'alternate',branches)[-1]
    loss=train_error(labels,PAIRS)
    single=train_error(labels,[(v,v) for v in TABLES])
    assert all(single[j]==loss[PAIRS.index((v,v))] for j,v in enumerate(TABLES))
    bayes=train_error(labels,GRID,True)
    common=TABLES[int(single.argmin())]
    chosen=dict(counter=[BASE]*2,latest=[[3]*4]*2,single=[common]*2,gap=PAIRS[int(loss.argmin())],bayes=GRID[int(bayes.argmin())])
    return dict(chosen=chosen,tables=TABLES,pairs=PAIRS,grid=GRID,single=single.tolist(),gap=loss.tolist(),bayes=bayes.tolist(),
                probes_sha=digest([v.tolist() for v in labels]))


def evaluate(labels,chosen):
    names=[m for m in METHODS if m!='bayes']
    snapshots=np.stack(list(iterate(*labels,tables=[chosen[m] for m in names])),axis=1)
    states={m:snapshots[:,:,:,i] for i,m in enumerate(names)}
    states['bayes']=np.stack(list(iterate(*labels,grid=[chosen['bayes']])),axis=1)[...,0]
    return states


def score(init,truth,steady,majority,kinds,q,states,cut,method):
    n=len(truth)
    idx=np.arange(n)[:,None]
    t=np.arange(24)
    follow=states>=(.5 if method=='bayes' else 2)
    pred=majority^(~np.take_along_axis(follow,kinds,axis=2))
    bad=pred!=truth
    prior=np.concatenate([init[:,None,:],pred[:,:-1]],axis=1)
    previous=np.concatenate([init[:,None,:],truth[:,:-1]],axis=1)
    damage=bad & (prior==previous) & (previous==truth)
    age=t-cut[:,None]
    window=(age>=3)&(age<10)
    changes=truth[idx,t,q]!=steady[idx,t,q]
    visible=np.zeros((n,24),bool)
    visible[:,3:]=np.logical_or.accumulate(changes[:,:21],axis=1)
    first=visible & (visible.cumsum(axis=1)==1)
    conflicts=np.zeros(n,int); immediate=conflicts.copy();harm=conflicts.copy()
    for i,u in zip(*np.where(first)):
        j=u-3;addr=q[i,j];c=kinds[i,j,addr]
        correct=truth[i,j,addr]==majority[i,j,addr]
        conflicts[i]=int(follow[i,u-1,c]!=correct)
        immediate[i]=int(conflicts[i] and follow[i,u,c]==correct)
        if immediate[i]:
            harm[i]=int(((kinds[i,u]==c)&bad[i,u]).sum())
    def count(x,mask):return (x&mask[:,:,None]).sum(axis=(1,2))
    scores=np.column_stack((count(bad,window),bad.sum((1,2)),damage.sum((1,2)),count(bad,(age>=0)&(age<3)),
        count(bad,window&~visible),count(bad,window&visible),conflicts,immediate,harm,bad[:,-1].sum(1)))
    assert np.array_equal(scores[:,0],scores[:,4]+scores[:,5])
    return scores,pred,visible


def live(seed,table,kind,majority,q,labels,reference):
    b=Backbone(public_seed(seed))
    p=Person('core',seed,b)
    keys=[15,37,72,79,88,93]
    p.lesson(keys,[2,2,2,3,2,3])
    last=[-24,-24]
    trace=[]
    state=p.state()
    birth=dict(state=state,sha=digest(state))
    for t in range(24):
        guard()
        before=p.directions(keys).tolist()
        assert before[2:]==[2,3,2,3]
        note=None
        if t>=3:
            j=t-3;addr=int(q[j]);c=int(kind[j,addr]);ok=bool(labels[j]);s=before[c]
            bucket=int(j-last[c]>2)
            new=table[bucket][s] if ok else 3-table[bucket][3-s]
            if new!=s:p.lesson([keys[c]],[new])
            note=[j,addr,c,ok,bucket,new];last[c]=j
        now=p.directions(keys).tolist()
        assert now[2:]==[2,3,2,3]
        pred=[int(v) if now[k]>=2 else 1-int(v) for k,v in zip(kind[t],majority[t])]
        state=p.state()
        trace.append(dict(before=before,feedback=note,now=now,pred=pred,reference=reference[t].tolist(),state=state,sha=digest(state)))
    return dict(seed=seed,keys=keys,birth=birth,trace=trace,shared=b.size+b.index_size,personal=p.gate.nbytes+p.places.nbytes,
                mismatch=sum(sum(x!=y for x,y in zip(r['pred'],r['reference'])) for r in trace))


def main(dest,pilot):
    guard()
    dest.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    fit_result=fit()
    training=time.perf_counter()-start
    chosen=fit_result['chosen']
    seeds=[116900] if pilot else list(range(116901,117029))
    ws=worlds(seeds)
    init=np.asarray([w['initial'] for w in ws]);cut=np.asarray([w['cut'] for w in ws])
    scores={}
    with (dest/'events.jsonl.gz').open('xb') as stream,gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as f:
        for w in ws:f.write(encode(w)+b'\n')
        for mode in ('alternate','random'):
            for branch in BRANCHES:
                guard()
                q,k,m,y,labels=ledger(ws,mode,[branch]*len(ws))
                states=evaluate(labels,chosen)
                if branch=='keep':steady=y;baseline=states;order=q
                assert np.array_equal(q,order)
                for stop in (0,8,14,21):
                    altered=labels[1].copy();altered[:,stop:]^=1
                    check=evaluate((labels[0],altered),chosen)
                    for name in METHODS:assert np.array_equal(check[name][:,:stop+3],states[name][:,:stop+3])
                for method,state in states.items():
                    key='/'.join((mode,branch,method))
                    detail,pred,visible=score(init,y,steady,m,k,q,state,cut,method)
                    assert np.array_equal(state[~visible],baseline[method][~visible])
                    scores[key]=detail.tolist()
                    if key=='alternate/both/gap':
                        core=live(seeds[0],chosen['gap'],k[0],m[0],q[0],labels[1][0],pred[0])
                        prev.base.write(dest/'core.json',core)
                    for i,s in enumerate(seeds):
                        f.write(encode([key,s,q[i].tolist(),labels[1][i,:21].tolist(),state[i].tolist(),pred[i].tolist()])+b'\n')
    totals={k:np.sum(v,axis=0).tolist() for k,v in scores.items()}
    samples=np.random.default_rng(1169).integers(len(seeds),size=(5000,len(seeds)))
    passed=True;tests={}
    for branch in BRANCHES:
        prefix='alternate/'+branch+'/'
        for other in METHODS[:-1]:
            diff=np.array(scores[prefix+'gap'])[:,0]-np.array(scores[prefix+other])[:,0]
            ci=np.quantile(diff[samples].mean(1),[.025,.975]).tolist()
            tests[branch+'/'+other]=dict(diff=int(diff.sum()),ci=ci,wins=int((diff<0).sum()),ties=int((diff==0).sum()))
            if branch in BRANCHES[1:4] and other in ('counter','single'):passed &= bool(diff.sum()<0 and ci[1]<0)
        if branch!='return':
            field=1 if branch=='keep' else 2
            passed &= totals[prefix+'gap'][field]<=totals[prefix+'counter'][field]
    files=[HERE/p for p in ('PLAN.md','experiment.py','audit.py')]+[Path(prev.__file__),Path(prev.base.__file__),HERE.parent/'active_1167/policy.py',prev.base.PREV,prev.base.twins.prev.HERE/'run.py',prev.base.twins.old.HERE/'run.py']
    files.extend(p for p in prev.base.twins.old.CORE.glob('*.py') if p.name!='stage.py')
    write(dest/'report.json',dict(seeds=seeds,fit=fit_result,columns=COLUMNS,scores=scores,totals=totals,tests=tests,
        passed=passed if not pilot else None,train_seconds=training,seconds=time.perf_counter()-start,
        python=sys.version.split()[0],numpy=np.__version__,sources={p.relative_to(ROOT).as_posix():prev.base.twins.prev.sha(p) for p in files}))
    print('selected',chosen,'core mismatches',core['mismatch'],'criterion',passed if not pilot else 'pilot')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args()
    main(args.dest,args.pilot)
