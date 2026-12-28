"""Check a transformed inputs, counterfactuals and all network transactions."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read


def truth(d,obj):
    if d:
        assert len(obj)==5
        x=int(obj[4]>obj[0])
        y=int(max(obj[1:4])>max(obj[::4]))
    else:
        grid=np.array(obj)
        assert grid.shape==(4,4) and np.count_nonzero(grid)==2
        x=int(np.count_nonzero(grid.sum(axis=1))==1)
        y=int(grid.sum()==2)
    return [x*y,x,y,1,max(x,y),1-abs(x-y),1-x*(1-y),1-y*(1-x)]


def retrain(d,m,rows,fit):
    seen=m['objects']
    assert not set(map(str,seen))&set(map(str,rows))
    labels=[truth(d,x)[0:4] for x in seen]
    assert m['answers']==labels and len(set(map(str,seen)))==len(seen)
    assert fit['raw']==m['raw']['logits']
    def vec(x):
        if d:
            return np.append((np.array(x)-sum(x)/5)*.2,1.)
        a,b=np.nonzero(x)
        counts=[0]*49
        for i in range(2):
            for j in range(2):
                counts[24+(a[i]-a[j])*7+b[i]-b[j]]+=1
        return np.array(counts+[np.sum(x)*.25,1.])
    x=np.stack(list(map(vec,seen)))
    test=np.stack(list(map(vec,rows)))
    rng=np.random.default_rng(3495+d)
    a=.3*rng.standard_normal((x.shape[1],32))
    b=.2*rng.standard_normal((33,4))
    for _ in range(1200):
        y=np.tanh(x@a)
        z=y@b[:-1]+b[-1]
        e=1/(1+np.exp(-z))-labels
        da=x.T@((1-y*y)*(e@b[:-1].T))
        db=np.vstack([y.T@e,e.sum(0)])
        a-=(.35/len(x))*da
        b-=(.35/len(x))*db
    calc=lambda t:np.tanh(t@a)@b[:-1]+b[-1]
    assert np.allclose(calc(test),fit['logits'],atol=1e-8,rtol=1e-8)
    assert ((calc(x)>0)!=labels).sum(0).tolist()==fit['errors']


def select(columns,gold,j):
    alive=[col for col in columns if col[0]]
    questions=[]
    while len(questions)<2:
        scores=[]
        for q in range(4):
            a=sum(col[q+1] for col in alive)
            scores.append(a*(len(alive)-a))
        if not max(scores):
            break
        q=scores.index(max(scores))
        questions.append(q)
        alive=[v for v in alive if v[q+1]==gold[q+1][j]]
    return questions


def consensus(columns,qs,gold,j,i):
    ok=[v[i+5] for v in columns if v[0] and all(v[q+1]==gold[q+1][j] for q in qs)]
    return ok[0] if ok and ok.count(ok[0])==len(ok) else None


def farthest(bank):
    seen={tuple(bank[0])}
    qs=[]
    for _ in range(2):
        scores=[min(sum(u!=v for u,v in zip(r,w)) for w in seen) for r in bank[1:5]]
        if not max(scores):
            break
        q=scores.index(max(scores))
        qs.append(q)
        seen.add(tuple(bank[q+1]))
    return qs


def verify(c,case,m,j,steps,turn,events):
    objects=[case['support']]+case['pool']+case['test']
    assert len(set(map(str,objects)))==17
    gold=[truth(c//2,r) for r in objects]
    flip=[r[0]>20 if c>=2 else min(np.nonzero(r)[1])>=2 for r in objects]
    assert not any(flip[:5])
    all8=list(zip(*gold))
    def bank(k):
        start=17*(c%2)
        return [[int(x>0) for x in r] for r in m[k][start:start+17]]
    rep=bank('logits')
    raw=bank('raw')
    qs=farthest(rep)
    other={'raw':farthest(raw),'filter':select(list(zip(*rep)),gold,j)}
    metrics={}
    actual=[]
    storage=0
    previous=[]
    assert len(steps)==len(events)==18
    for i,(step,e) in enumerate(zip(steps,events)):
        q=None
        cmp=None
        if i<4:
            k=i
            v=[2,3,0,1][i]
        elif i<6:
            k=v=None
            if i-4<len(qs):
                k=i-4
                q=qs[k]
                v=gold[q+1][j]
        else:
            want=gold[i-1][j]
            def transfer(matrix,questions):
                for t in [0]+[q+1 for q in questions]:
                    if matrix[i-1]==matrix[t]:
                        return gold[t][j]
                return None
            action=transfer(rep,qs)
            k=None if action is None else 2+int(action!=turn)
            v=(i+turn)%4
            pred=dict(live=action,table=action,exact=None,all8=consensus(all8,qs,gold,j,i-6),
                      raw=transfer(raw,other['raw']),filter=consensus(list(zip(*rep)),other['filter'],gold,j,i-6))
            known={name:consensus(all8,r,gold,j,i-6) is not None for name,r in other.items()}
            shifted=bool(flip[i-1])
            cmp=dict(want=want,pred=pred,qs=other,known=known,flip=shifted)
            for name,x in pred.items():
                z=metrics.setdefault(name,dict(correct=0,spread=0,miss=0,defer=0,unneeded=0,unsafe=0,
                                               flip=0,stress=0,skipFlip=0))
                z['correct']+=int(x==want)
                z['spread']+=int(x==1 and want==0)
                z['miss']+=int(x==0 and want==1)
                z['defer']+=int(x is None)
                safe=known.get(name,pred['all8'] is not None)
                z['unneeded']+=int(x is None and safe)
                z['unsafe']+=int(x is not None and not safe)
                z['flip']+=int(shifted)
                z['skipFlip']+=int(x is None and shifted)
                z['stress']+=int(x is not None and (x==want)==shifted)
        assert (step['queries'][j],step['destinations'][j],step['values'][j])==(q,k,v)
        changed=step['before'][j]!=step['after'][j]
        if i:
            assert steps[i-1]['after'][j]==step['before'][j]
        stats=step['stats'][j]
        if k is None:
            assert stats is None and not changed
        else:
            assert set(stats)=={'m2.','m4.'}
            if i<4:
                actual.append(v)
            else:
                actual[k]=v
        n=len(actual)
        r=step['reads'][j]
        vals=[max(range(4),key=lambda m:a[m]+b[m]) for a,b in r['score'][:n]]
        low=sum(np.mean(c)<=.99 for c in r['coverage'][:n])
        bad=sum(z['rank']!=n or z['current']>1e-6 or z['spill']>1e-6 for z in (stats or {}).values())
        rev=vals!=r['reverse'][:n] or r['scoreGap']>1e-6 or r['coverGap']>1e-6
        spill=sum(x!=vals[m] and m!=k for m,x in enumerate(previous))
        assert e==dict(q=q,k=k,value=v,read=vals,sim=actual,compare=cmp,low=low,invalid=bad,
                       reverse=rev,spill=spill,changed=changed)
        storage+=low+bad+int(rev)+spill+int(actual!=vals)
        previous=vals
    return dict(methods=metrics,qs=qs,other=other,storage=storage,table=0)


def audit(root):
    fit=read(root/'fit.json')
    prior=read(ROOT.parent/'induction_1295/results/fit.json')
    assert fit['cases']==prior['cases']
    for d,m in enumerate(prior['models']):
        rows=[r for case in fit['cases'][2*d:2*d+2] for r in [case['support']]+case['pool']+case['test']]
        retrain(d,m,rows,fit['models'][d])
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    groups={}
    checks={}
    for turn,seed in enumerate(('282000','283000')):
        data=read(root/(seed+'.json.gz'))
        assert data['items']==[[19,26,34],[19,25,35],[18,25,35],[16,24,34]]
        assert len(data['groups'])==4 and data['weights'] and data['seed']==int(seed)
        for c,batch in enumerate(data['groups']):
            key=seed+'/'+str(c)+'/'
            for j in range(8):
                name=key+str(j)
                groups[name]=verify(c,fit['cases'][c],fit['models'][c//2],j,batch['steps'],turn,rows[name])
            gs=[groups[key+str(j)] for j in range(8)]
            checks[key+'storage']=sum(g['storage']+g['table'] for g in gs)==0
            a=[g['methods']['live'] for g in gs]
            checks[key+'actions']=all(z['correct']+z['defer']==12 and not(z['unsafe'] or z['unneeded']) for z in a)
            checks[key+'coverage']=all(z['correct']>=[9,6][c%2] for z in a)
            checks[key+'gain']=all(any(z['correct']>0 for z in half) for half in (a[:4],a[4:]))
    assert set(rows)==set(groups)
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified independent fits, learned policies and world comparisons.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
