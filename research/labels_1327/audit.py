"""Rebuild every held-out example, feature count and prediction independently."""
from pathlib import Path
import math
import sys
import numpy as np
from itertools import combinations,product
from train import ROOT,read,fit_model,fingerprint


def dataset():
    rng=np.random.default_rng(761327)
    for case,d,n,q in [('base',3,8,12),('wide',5,12,24),('higher',5,12,24)]:
        for task in range(96):
            k=3 if case=='higher' else int(rng.integers(1,3))
            order=rng.permutation(d)[:k]
            vocab=rng.permutation(1000)
            xs=[]
            ys=[]
            for v in rng.permutation(3**d)[:n+q]:
                x=tuple(int(v//3**j%3) for j in reversed(range(d)))
                token=0
                for j in order[::-1]:
                    token=3*token+x[j]
                xs.append(x)
                ys.append(int(vocab[token]))
            assert len(set(xs))==len(xs)
            yield f'{case}/{task}',list(zip(xs[:n],ys[:n])),xs[n:],ys[n:]


def rebuild(params,examples,queries,z):
    d=len(queries[0])
    pairs=list(combinations(examples,2))
    strength=[]
    w,v,b=params
    for j in range(d):
        numbers=[0]*4
        for (x,y),(l,r) in pairs:
            numbers[2*int(x[j]!=l[j])+int(y!=r)]+=1
        assert numbers==z['counts'][j]
        h=np.tanh(w.T@np.array([math.log1p(k) for k in numbers]+[1.]))
        strength.append(math.log1p(math.exp(float(v@h))))
    vocab=sorted({y for x,y in examples})
    subsets=[cols for m in (1,2) for cols in combinations(range(d),m)
             if all(all(x[j]==l[j] for j in cols)==(y==r) for (x,y),(l,r) in pairs)]
    out=dict(learned=[],nearest=[],logic=[],exact=[])
    for i,q in enumerate(queries):
        weights={y:0. for y in vocab}
        close=[]
        for x,y in examples:
            missing=[j for j in range(d) if q[j]!=x[j]]
            weights[y]+=math.exp(float(b[0])-sum(strength[j] for j in missing))
            close.append((len(missing),y))
        dist=min(close)[0]
        best={y for n,y in close if n==dist}
        out['exact'].append(-1)
        out['nearest'].append(next(iter(best)) if len(best)==1 else -1)
        options=[next((y for x,y in examples if all(x[j]==q[j] for j in cols)),-1) for cols in subsets]
        out['logic'].append(options[0] if len(set(options))==1 else -1)
        vals=np.array(list(weights.values())+[1.])
        vals/=vals.sum()
        assert np.max(abs(vals-np.array(z['p'][i])*1e-7))<5.001e-8
        out['learned'].append(next((t for t,p in zip(vocab,vals) if p>=.75),-1))
    assert out['learned']==z['actions']
    return out


def audit(root):
    fit=read(root/'fit.json')
    assert fit==dict(seed=761327,count=96,conditions=dict(base=[3,8,12],wide=[5,12,24],higher=[5,12,24]))
    rows=read(root/'decisions.json.gz')
    assert len(rows)==1728
    groups={}
    checks={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        params,trace=fit_model(int(seed))
        assert trace==raw['trace'] and len(raw['records'])==288
        for key,lessons,questions,gold in dataset():
            case=key.split('/')[0]
            rec=raw['records'][key]
            snap=rec['snapshot']
            assert fingerprint(snap['body'])==snap['checksum']
            assert snap['body']==dict(d=len(questions[0]),version=len(lessons)+1,
                                      slots=[[list(x),y] for x,y in lessons])
            for stage,examples in [('bad',[(lessons[0][0],1001)]+lessons[1:]),('clean',lessons),('remove',lessons[1:])]:
                out=rebuild(params,examples,questions,rec['stages'][stage])
                known=[y in {r for x,r in examples} for y in gold]
                assert rows[seed+'/'+key+'/'+stage]==dict(gold=gold,known=known,methods=out)
                group=groups.setdefault(seed+'/'+case+'/'+stage,{})
                for m,pred in out.items():
                    z=group.setdefault(m,dict(n=0,known=0,correct=0,wrong=0,missing_error=0,defer=0,cost=0))
                    correct=sum(p==y for p,y in zip(pred,gold))
                    skip=pred.count(-1)
                    wrong=len(gold)-skip-correct
                    z['n']+=len(gold)
                    z['known']+=sum(known)
                    z['correct']+=correct
                    z['wrong']+=wrong
                    z['defer']+=skip
                    z['missing_error']+=sum(p>=0 and not ok for p,ok in zip(pred,known))
                    z['cost']+=4*wrong+skip
        for case in ('base','wide','higher'):
            k=seed+'/'+case
            g=groups[k+'/clean']
            main=g['learned']
            checks[k+'/error']=main['wrong']/main['n']<=.05
            checks[k+'/acc']=main['correct']/main['known']>=(.5 if case=='higher' else .7)
            if case!='higher':
                checks[k+'/cost']=all(main['cost']<g[m]['cost'] for m in ('nearest','exact'))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified task separation, active evidence, copy probabilities and all decisions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
