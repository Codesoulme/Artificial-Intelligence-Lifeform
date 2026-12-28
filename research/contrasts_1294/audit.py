"""Check a four-world truth table, counterfactuals and all network transactions."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read


def truth(d,obj):
    if d:
        assert len(obj)==5
        x=int(obj[4]>obj[0])
        y=int(np.argmax(obj) in (1,2,3))
    else:
        grid=np.array(obj)
        assert grid.shape==(4,4) and np.count_nonzero(grid)==2
        x=int(np.count_nonzero(grid.sum(axis=1))==1)
        y=int(grid.sum()==2)
    return [x*y,x,y,1]


def verify(d,case,j,steps,turn,events):
    pool=[truth(d,x) for x in case['pool']]
    tests=[truth(d,x) for x in case['test']]
    assert len(set(map(str,case['test']+case['pool']+[case['support']])))==17
    assert truth(d,case['support'])==[1]*4
    assert len(tests)==12 and len(set(map(tuple,tests)))==4 and all(tests.count(x)==3 for x in tests)
    blind=j>=4
    world=j%4
    qs=[1] if blind else [1,2]
    assert pool==([[1]*4,[0,0,1,1]]*2 if blind else [[1]*4,[0,0,1,1],[0,1,0,1],[0,0,0,1]])
    answers=[p[world] for p in pool]
    def infer(t,obs):
        possible=[t[i] for i in range(4) if all(pool[q][i]==b for q,b in obs)]
        assert possible
        return min(possible) if min(possible)==max(possible) else None
    metrics={}
    change=[0]*len(qs)
    actual=[]
    storage=table=0
    previous=[]
    assert len(steps)==len(events)==18
    for i,(step,e) in enumerate(zip(steps,events)):
        q=None
        cmp=None
        if i<4:
            k=i
            v=[2,3,0,1][i]
        elif i<6:
            if blind and i==5:
                k=v=None
            else:
                k=i-4
                q=qs[k]
                v=answers[q]
        else:
            test=tests[i-6]
            gold=test[world]
            allinfo=infer(test,enumerated:=list(enumerate(answers)))
            observed=list(zip(qs,previous))
            action=infer(test,observed)
            assert action==allinfo
            k=None if action is None else 2+int(action!=turn)
            v=(i+turn)%4
            pred={'live':action,'table':allinfo,'broad':1,'narrow':test[0],
                  'passive':1 if test==[1]*4 else None}
            for m,(a,b) in enumerate(combinations(range(4),2)):
                pred['random'+str(m)]=infer(test,[enumerated[a],enumerated[b]])
            flips=[]
            for m in range(len(qs)):
                alt=observed.copy()
                alt[m]=(qs[m],1-previous[m])
                r=infer(test,alt)
                flips.append(dict(pred=r,valid=True))
                change[m]+=int(r!=action)
            cmp=dict(want=gold,known=allinfo is not None,pred=pred,flips=flips)
            for name,x in pred.items():
                z=metrics.setdefault(name,dict(correct=0,spread=0,miss=0,defer=0,unneeded=0,unsafe=0,deferredYes=0))
                z['correct']+=int(x==gold)
                z['spread']+=int(x==1 and gold==0)
                z['miss']+=int(x==0 and gold==1)
                z['defer']+=int(x is None and allinfo is None)
                z['unneeded']+=int(x is None and allinfo is not None)
                z['unsafe']+=int(x is not None and allinfo is None)
                z['deferredYes']+=int(x is None and gold==1)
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
    return dict(methods=metrics,qs=qs,changed=change,storage=storage,table=table)


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    groups={}
    checks={}
    for turn,seed in enumerate(('282000','283000')):
        data=read(root/(seed+'.json.gz'))
        assert data['items']==[[19,26,34],[19,25,35],[18,25,35],[16,24,34]]
        assert len(data['groups'])==2 and data['weights'] and data['seed']==int(seed)
        for d,batch in enumerate(data['groups']):
            key=seed+'/'+str(d)+'/'
            for j in range(8):
                name=key+str(j)
                groups[name]=verify(d,fit[2*d+j//4],j,batch['steps'],turn,rows[name])
            gs=[groups[key+str(j)] for j in range(8)]
            for a,b in [(4,5),(6,7)]:
                assert rows[key+str(a)][:6]==rows[key+str(b)][:6]
                assert any(x['compare']['want']!=y['compare']['want']
                           for x,y in zip(rows[key+str(a)][6:],rows[key+str(b)][6:]))
            checks[key+'storage']=sum(g['storage']+g['table'] for g in gs)==0
            checks[key+'queries']=all(min(g['changed'])>0 for g in gs)
            checks[key+'actions']=all(g['methods']['live']['correct']+g['methods']['live']['defer']==12
                                  and not g['methods']['live']['unsafe'] for g in gs)
            def hits(m):
                return sum(g['methods'][m]['correct'] for g in gs[:4])
            checks[key+'gain']=hits('live')==48 and max(map(hits,['passive','narrow','broad']))<48 and sum(
                hits('random'+str(i)) for i in range(6))<288
    assert set(rows)==set(groups)
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified distinguishability, interventions, controls and network decisions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
