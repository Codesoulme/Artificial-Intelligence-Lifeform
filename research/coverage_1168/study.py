"""Paired evaluation of coverage and training diversity under random change times."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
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
PREV=HERE.parent/'active_1167'
sys.path.insert(0,str(PREV))
import run as base
from policy import classify, move

METHODS=('random','alternate','original','original_cap','broad','broad_cap')
BRANCHES=('keep','split','unanimous','both')


def fit(broad):
    # Independent replay of the T1167 training windows on identical random probes.
    count=np.zeros((2,4,3),int)
    reward=np.zeros_like(count)
    for seed in range(61000,61512):
        if seed%32==0:base.guard()
        _,votes,q,ys=base.scenario(seed,bool(seed%2))
        kind=(seed//2)%2
        if kind and broad and (seed//4)%2:kind=2
        log=[]
        for t,j in enumerate(q):
            c,m=classify(votes[t])[j]
            log.append((c,m==ys[kind][t][j]))
        for t in range(18):
            def replay(omit):
                total=0
                state=[2,2]
                for u in range(t+7):
                    if u>=3 and u-3!=omit:
                        c,ok=log[u-3]
                        state[c]=move(state[c],ok)
                    if u==t:
                        c=log[t][0]
                        key=(c,state[c],sum(a==c for a,b in log[max(0,t-2):t]))
                    if u>=t+3:
                        c,ok=log[u]
                        total+=int((state[c]>=2)!=ok)
                return total,key
            full,key=replay(None)
            skipped,other=replay(t)
            assert key==other
            count[key]+=1
            reward[key]+=skipped-full
    return dict(counts=count.tolist(),gains=reward.tolist(),values=(reward/(count+8)).tolist())


def environment(seed):
    rng=np.random.default_rng(300000+seed)
    reverse=bool(rng.integers(2))
    cut=int(rng.integers(9,15))
    init,votes,order,ys=base.scenario(seed,reverse)
    truth=np.array(ys[0])
    split=np.ptp(np.array(votes),axis=-1)>0
    after=np.arange(24)[:,None]>=cut
    targets=[truth,truth^(after&split),truth^(after&~split),truth^after]
    return dict(seed=seed,initial=init,cut=cut,reverse=reverse,votes=votes,order=order,
                truth={k:y.tolist() for k,y in zip(BRANCHES,targets)})


def choose(method,table,levels,recent,ballot,offset,t):
    if method=='random':return offset
    if method=='alternate':priority=[int(t%2==c) for c in (0,1)]
    else:
        priority=[table[c][levels[c]][recent.count(c)] for c in (0,1)]
        if method.endswith('_cap') and len(recent)==2 and recent[0]==recent[1]:
            priority[1-recent[0]]=10.
    return max(((offset+i)%4 for i in range(4)),key=lambda j:priority[ballot[j][0]])


def simulate(method,table,votes,order,truth):
    levels=[2,2]
    pending=[]
    rows=[]
    for t,raw in enumerate(votes):
        if t>=3:
            j,c,m=pending.pop(0)
            levels[c]=move(levels[c],truth[t-3][j]==m)
        ballot=classify(raw)
        q=choose(method,table,levels,[v[1] for v in pending],ballot,order[t],t)
        pending.append((q,*ballot[q]))
        rows.append([q,levels.copy(),[m^int(levels[c]<2) for c,m in ballot]])
    return rows


def score(world,br,rows):
    y=world['truth'][br]
    cut=world['cut']
    wait=7
    damage=[]
    errors=[]
    prev=prior=world['initial']
    for t,(q,lv,pred) in enumerate(rows):
        if y[t][q]!=world['truth']['keep'][t][q]:wait=min(wait,t-cut)
        damage.append(sum(a==b==c!=d for a,b,c,d in zip(prior,prev,y[t],pred)))
        errors.append(sum(a!=b for a,b in zip(pred,y[t])))
        prev,prior=pred,y[t]
    return [sum(errors[cut+3:cut+10]),sum(errors),sum(damage),sum(errors[cut:cut+3]),
            sum(damage[cut:cut+3]),wait,int(wait==7)]


def main(out,pilot):
    base.guard()
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    saved=json.loads((PREV/'results/report.json').read_bytes())
    tables={'original':fit(False),'broad':fit(True)}
    assert tables['original']==saved['table']
    train=time.perf_counter()-start
    seeds=[116800] if pilot else list(range(116801,116929))
    scores={}
    with (out/'events.jsonl.gz').open('xb') as stream,gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as f:
        for seed in seeds:
            base.guard()
            world=environment(seed)
            traces={}
            for method in METHODS:
                table=tables['broad' if method.startswith('broad') else 'original']['values']
                for br in BRANCHES:
                    key=br+'/'+method
                    rows=simulate(method,table,world['votes'],world['order'],world['truth'][br])
                    first=min([t+3 for t,(q,_,_) in enumerate(rows) if world['truth'][br][t][q]!=world['truth']['keep'][t][q]]+[24])
                    if br!='keep':assert rows[:first]==traces['keep/'+method][:first]
                    traces[key]=rows
                    scores.setdefault(key,[]).append(score(world,br,rows))
            f.write(base.twins.old.encode([world,traces])+b'\n')
    totals={k:np.sum(v,axis=0).tolist() for k,v in scores.items()}
    samples=np.random.default_rng(1168).integers(len(seeds),size=(5000,len(seeds)))
    tests={}
    passed=True
    for b in BRANCHES:
        target=b+'/broad_cap'
        for m in METHODS[:-1]:
            delta=np.array(scores[target])[:,0]-np.array(scores[b+'/'+m])[:,0]
            ci=np.quantile(delta[samples].mean(1),[.025,.975]).tolist()
            tests[b+'/'+m]=dict(delta=int(delta.sum()),ci=ci,wins=int((delta<0).sum()),ties=int((delta==0).sum()))
            if b!='keep' and m in ('random','alternate'):passed &= bool(delta.sum()<0 and ci[1]<0)
        field=0 if b=='keep' else 2
        passed &= totals[target][field]<=totals[b+'/random'][field]
    paths=[HERE/p for p in ('PLAN.md','study.py','audit.py')]+[PREV/p for p in ('run.py','policy.py','results/report.json')]+[base.PREV,base.twins.prev.HERE/'run.py',base.twins.old.HERE/'run.py']
    base.write(out/'report.json',dict(seeds=seeds,methods=METHODS,branches=BRANCHES,tables=tables,
        columns=['window','all','damage','early_error','early_damage','extra_wait_capped_7','censored'],
        scores=scores,totals=totals,tests=tests,passed=passed if not pilot else None,train_seconds=train,
        seconds=time.perf_counter()-start,numpy=np.__version__,sources={p.relative_to(HERE.parents[1]).as_posix():base.twins.prev.sha(p) for p in paths}))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args()
    main(args.dest,args.pilot)
