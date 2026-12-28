"""Audit by tracing every complete map and grouping equal intermediate paths."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
import numpy as np
from train import ROOT,read

RULES=[tuple(map(int,f'{p:06b}'[::-1])) for p in range(64)]
TASKS=[(a,w) for n in (2,3) for a in [0,1] for w in product(range(3),repeat=n)]
ARMS=['direct','local','first','guided']


def parse(x):
    left,right=x['text'][:-1].split('出发，依次执行')
    return int('现在' in left),tuple('青白赤'.index(c) for c in right.split('、'))


def follow(rule,q):
    a,seq=q
    edges=set()
    for op in seq:
        j=op*2+a
        a=rule[j]
        edges.add((j,a))
    return a,frozenset(edges)


def domain(sets):
    # A shared path requires a full rule that can generate both paths.
    while True:
        if not all(sets):
            return None
        removed=False
        for s in sets:
            for path in list(s):
                if any(not any(path&other for other in group) for group in sets):
                    s.remove(path)
                    removed=True
        if not removed:
            break
    allowed=[]
    for j in range(6):
        support=[{RULES[p][j] for path in group for p in path} for group in sets]
        allowed.append(sorted(set.intersection(*support)))
    return allowed if all(allowed) else None


def observed(domains,test):
    x,ops=test
    finals=set()
    for d in domains:
        states=[x]
        for op in ops:
            states=list(set().union(*(d[op*2+i] for i in states)))
        finals.update(states)
    return finals.pop() if len(finals)==1 else None


def audit(root):
    old=ROOT.parent/'ordered_1352/results'
    prev=ROOT.parent/'inversion_1353/results'
    fit=read(root/'fit.json')
    assert fit==dict(seen=read(prev/'fit.json')['seen'],lengths=[4,6])
    rows=read(root/'decisions.json.gz')
    assert len(rows)==256
    groups={}
    checks={}
    bank={}
    for q in TASKS:
        for a in (0,1):
            grouped={}
            for i,rule in enumerate(RULES):
                y,path=follow(rule,q)
                if y==a:
                    grouped.setdefault(path,set()).add(i)
            bank[q,a]={frozenset(v) for v in grouped.values()}
    for seed in ('282000','283000'):
        source=read(old/'fit.json')[seed]
        archive=read(old/'decisions.json.gz')[seed]['pop']
        model=read(prev/(seed+'.json.gz'))
        a,b,c,d=map(np.array,model['learned']['full'])
        raw=read(root/(seed+'.json.gz'))
        tests=[parse(x) for x in source['test']]
        for length in ('4','6'):
            for tag in ['new','seen']:
                key=seed+'/'+length+'/'+tag
                totals={m:Counter() for m in ARMS}
                known=unique=count=0
                for p,rule in enumerate(RULES):
                    if (p in fit['seen'])!=(tag=='seen'):
                        continue
                    r=raw[length][p]
                    qs=[parse(source['pool'][i]) for i in archive[p]['ids'][:int(length)]]
                    ids=[TASKS.index(q) for q in qs]
                    ans=[follow(rule,q)[0] for q in qs]
                    assert ids==r['ids'] and ans==r['feedback']
                    z=b.copy()
                    for i,y in zip(ids,ans):
                        z+=a[i]+(a[i+72] if y else -a[i+72])
                    scores=np.tanh(z)@c+d
                    assert np.allclose(scores,r['score'],rtol=0,atol=1e-10)
                    if length=='6':
                        assert np.allclose(scores,model['scores']['full'][p],rtol=0,atol=1e-10)
                    original=[bank[q,y].copy() for q,y in zip(qs,ans)]
                    keep=set.intersection(*(set().union(*s) for s in original))
                    assert p in keep
                    base=domain([s.copy() for s in original])
                    ambiguous=[i for i,v in enumerate(base) if len(v)>1]
                    labels=[follow(rule,q)[0] for q in tests]
                    certainty=[len({follow(RULES[i],q)[0] for i in keep})==1 for q in tests]
                    count+=1
                    unique+=int(len(keep)==1)
                    known+=sum(certainty)
                    record=rows[key+'/'+str(p)]
                    assert record['truth']==labels and record['known']==certainty and record['keep']==sorted(keep)
                    for m in ARMS:
                        pos=None
                        tables=[base]
                        if m=='direct':
                            tables=[[[int(v>0)] for v in scores]]
                        elif m!='local' and ambiguous:
                            pos=min(ambiguous) if m=='first' else min(ambiguous,key=lambda j:abs(scores[j]))
                            tables=[]
                            for v in (0,1):
                                extra={frozenset(i for i,t in enumerate(RULES) if t[pos]==v)}
                                trial=domain([s.copy() for s in original]+[extra])
                                if trial is not None:
                                    tables.append(trial)
                        answers=[observed(tables,q) for q in tests]
                        assert r['methods'][m]==dict(pos=pos,tables=tables,answers=answers)
                        cover=set()
                        for table in tables:
                            cover.update(product(*table))
                        skip=answers.count(None)
                        right=sum(x==y for x,y in zip(answers,labels))
                        metrics=dict(right=right,skip=skip,wrong=16-right-skip,
                            unsafe=sum(x is not None and not k for x,k in zip(answers,certainty)),
                            miss=sum(x is None and k for x,k in zip(answers,certainty)),
                            single=int(len(cover)==1),empty=int(not cover),lost=int(rule not in cover),
                            excluded=int(any(RULES[i] not in cover for i in keep)),split=int(pos is not None))
                        assert record['methods'][m]==metrics
                        if m!='direct':
                            assert not metrics['excluded'] and not metrics['unsafe'] and not metrics['wrong']
                        totals[m].update(metrics)
                groups[key]=dict(n=count,known=known,unique=unique,methods=totals)
                out=totals['guided']
                checks[key+'/sound']=sum(out[m] for m in ('wrong','unsafe','lost','excluded','empty'))==0
                checks[key+'/coverage']=out['right']>=.95*known
                if length=='6' and tag=='new':
                    checks[key+'/direct']=out['right']>totals['direct']['right']
        sums=[sum(groups[seed+'/'+n+'/new']['methods'][m]['right'] for n in ('4','6'))
              for m in ['first','local','guided']]
        checks[seed+'/benefit']=sums[2]>max(sums[:2])
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified neural scores, paths, compatibility, abstentions and counts.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
