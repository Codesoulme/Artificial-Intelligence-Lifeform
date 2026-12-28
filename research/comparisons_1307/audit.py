"""Replay feedback with bitsets of candidate explanations and verify both budgets."""
from pathlib import Path
import sys
import numpy as np
from itertools import combinations
from collections import Counter
from train import ROOT,read,fit_model
from calibration_1306.audit import lookup,check_person


def bitsets(bank):
    pred,test=bank
    assert pred.min()>=0 and pred.max()<=1
    cols=[sum(1<<j for j,v in enumerate(col) if v==1) for col in pred.T.tolist()]
    questions=list(combinations(range(len(cols)),2))
    return cols+[cols[i]^cols[j] for i,j in questions],test,questions


def replay(method,k,answers,data):
    masks,test,pairs=data
    n=len(answers)
    log=[]
    alive=(1<<len(test))-1
    effort=0
    if method=='full':
        for addr,y in enumerate(answers):
            alive&=masks[addr] if y else ~masks[addr]
        effort=n
    else:
        while alive.bit_count()>1:
            if len(log)>=(16 if method=='long' else 8) or (method=='effort' and effort==8):
                break
            width=n if method in ('long','single') or (method=='effort' and effort==7) else len(masks)
            size=alive.bit_count()
            best=0
            for i in range(width):
                yes=(masks[i]&alive).bit_count()
                quality=yes*(size-yes)
                if quality>best:
                    best,addr=quality,i
            if not best:
                break
            if addr<n:
                y=answers[addr]
                effort+=1
            else:
                u,v=pairs[addr-n]
                y=int(answers[u]!=answers[v])
                effort+=2
            if k=='flip' and not log:
                y=1-y
            alive&=masks[addr] if y else ~masks[addr]
            log.append([addr,y,alive.bit_count()])
    if method=='effort':
        assert effort<=8
    keep=[i for i in range(len(test)) if alive&(1<<i)]
    now=[]
    for col in test[keep].T.tolist():
        known=set(col)
        now.append(min(known) if len(known)==1 and min(known)>=0 else -4)
    return dict(log=log,live=keep,now=now,cost=effort,bits=n if method=='full' else len(log))


def tally(records):
    v=Counter()
    for y,r,ceiling in records:
        v['total']+=len(y)
        v['bits']+=r['bits']
        v['cost']+=r['cost']
        v['maxAsk']=max(v['maxAsk'],r['bits'])
        v['many']+=int(len(r['live'])>1)
        v['empty']+=int(not r['live'])
        for a,b,c in zip(y,r['now'],ceiling,strict=True):
            v['valid']+=int(a>=0)
            if b!=-4:
                v['over']+=int(b!=c)
                v['correct' if a==b else 'wrong']+=1
    return {s:v[s] for s in 'total bits cost maxAsk many empty valid over correct wrong'.split()}


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    stats=read(root/'score.json')
    assert set(fit)=={'8','10','12','14'} and len(rows)==128
    groups={}
    checks={}
    methods=['single','effort','long','joint','table','full']
    cases=['clean','swap','flip','double']
    for seed in ['282000','283000']:
        data=read(root/(seed+'.json.gz'))
        params,trace=fit_model(int(seed))
        assert trace==data['trace'] and set(data['rows'])==set(fit)
        for width,seq in fit.items():
            assert len(seq)==len(data['rows'][width])==16
            name=seed+'/'+width
            w=int(width)
            kernels=lookup(w,params['relative'])
            diffs=Counter()
            agg={(k,m):[] for k in cases for m in methods}
            for j,t in enumerate(seq):
                r=data['rows'][width][j]
                worlds,gold,tables,answers=check_person(w,t,r,kernels)
                assert list(worlds)==cases
                expect={}
                neural=bitsets(tables['neural'])
                exact=bitsets(tables['table'])
                for m in methods:
                    bank=exact if m in ('table','full') else neural
                    expect[m]={k:replay(m,k,y,bank) for k,y in zip(cases,answers)}
                assert r['events']==expect and rows[name+'/'+str(j)]==dict(gold=gold,events=expect)
                for k in cases:
                    diffs[k]+=int(expect['joint'][k]!=expect['table'][k])
                    for m in methods:
                        agg[k,m].append((gold[k],expect[m][k],expect['full'][k]['now']))
            for k in cases:
                label=name+'/'+k
                v={m:tally(agg[k,m]) for m in methods}
                groups[label]=dict(variants=v,diff=diffs[k])
                if k in ('clean','swap'):
                    z=v['joint']
                    checks[label]=z['maxAsk']<9 and z['wrong']+z['over']==0 and z['correct']*100>=95*v['full']['correct']
                    if k=='clean':
                        gap=z['correct']-v['single']['correct']
                        checks[label+'/gain']=gap>0 if w in (12,14) else gap>=0
    assert stats==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified comparisons and the all-question ceiling.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
