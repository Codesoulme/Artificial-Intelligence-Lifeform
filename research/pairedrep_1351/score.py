"""Paired fees, world-level sign tests and group-level detection latency."""
from pathlib import Path
import math
import sys
import time
from train import (ROOT,read,save,digest,SEEDS,fingerprint,np,MAIN,ARMS,
                   world,phases,frozen)


def summarize(record,k,u):
    data=world(u,k)
    start,end=phases(u)
    y=np.array([a[2] for a in data])
    old=np.array([a[1][:,0] for a in data])
    correct=old==y
    scores={}
    for arm in ARMS:
        a=old.copy()
        for i,d in enumerate(record[arm[0]]):
            assert len(set(d['idx']))==len(d['idx'])==32
            a[i,d['idx']]=d[arm[-1]]
        right=a==y
        wrong=(a>=0)&~right
        skip=a<0
        scores[arm]=dict(repair=int((~correct&right).sum()),damage=int((correct&wrong).sum()),
                         skip=int(skip.sum()),wrong=int(wrong.sum()),cost=int(skip.sum()+4*wrong.sum()))
    restored=np.arange(64)[:,None]>=end+8
    true=np.rint(1e7*np.array([a[0][:,1] for a in data])).astype(np.int64)
    errors={}
    for m in ('G','F'):
        delta=(np.array([d[m+'p'] for d in record['G']],dtype=np.int64)-true)[restored]
        errors[m]=int(delta@delta)
    states=np.array([d['regime'] for d in record['G']])
    lag=dict(change=[],back=[])
    for j,(a,b) in enumerate(zip(start[::32],end[::32])):
        if a>=64:
            continue
        for name,ok in [('change',states[a:b,j]==1),('back',states[b:,j]==0)]:
            first=np.flatnonzero(ok[1:]&ok[:-1])
            lag[name].append(int(first[0]) if len(first) else -1)
    return dict(scores=scores,errors=errors,restored=int(restored.sum()),
                false=int(states[:,start[::32]==100].sum()),lag=lag)


def evaluate(cfg,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        snap=read(root/(seed+'.json.gz'))
        assert fingerprint(frozen(seed)[1])==snap['model']
        for k,base in zip(cfg['widths'],cfg['seeds']):
            for j in range(cfg['count']):
                key=f'{k}/{j}'
                rows[seed+'/'+key]=summarize(snap['records'][key],k,base+j)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for k in fit['widths']:
            key=f'{seed}/{k}'
            block=[rows[f'{key}/{j}'] for j in range(fit['count'])]
            totals={m:sum(v['scores'][m]['cost'] for v in block) for m in ARMS}
            errors={m:sum(v['errors'][m] for v in block) for m in ('G','F')}
            wins=sum(v['scores']['GG']['cost']<v['scores']['GF']['cost'] for v in block)
            losses=sum(v['scores']['GG']['cost']>v['scores']['GF']['cost'] for v in block)
            n=wins+losses
            tail=sum(math.comb(n,j) for j in range(wins,n+1))
            groups[key]=dict(totals=totals,errors=errors,wins=wins,losses=losses,tail=tail,denom=2**n,
                    restored=sum(v['restored'] for v in block),false=sum(v['false'] for v in block),
                    within=sum(2*v['errors']['G']<=3*v['errors']['F'] for v in block),
                    lag={s:[t for v in block for t in v['lag'][s]] for s in ('change','back')})
            for m in ('GF','FF','O'):
                checks[key+'/'+m]=totals['GG']<totals[m]
            checks[key+'/sign']=20*tail<=2**n
            checks[key+'/return']=2*errors['G']<=3*errors['F']
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration))
    print('Checked response transfer',doc['keep'])
