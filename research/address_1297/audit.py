"""Check a address mapping, counterfactuals and all network transactions."""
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


def verify(fit,d,turn,j,steps,events):
    actual=[]
    storage=table=0
    previous=[]
    stale=None
    results=[{k:dict(correct=0,wrong=0,skip=0) for k in ('live','clear','table','shift','stale')} for _ in range(2)]
    assert len(steps)==len(events)==47
    changes=[]
    for i,(step,e) in enumerate(zip(steps,events)):
        cmp=None
        if i<18:
            k=i
            v=2 if i<16 else i-16
        elif i in (18,19,20,33,34):
            side=d if i<21 else 1-d
            q={18:0,19:4,20:2,33:3,34:4}[i]
            k={0:15,4:1,2:3,3:5}[q]
            v=truth(side,fit[side]['objects'][q])[j]^int(i==34)
        else:
            phase=int(i>=35)
            side=d if phase else 1-d
            q=i-(35 if phase else 21)
            key=[5,15,1,3][q%4]
            def dest(z):
                return 16+int(turn!=z) if z<2 else None
            k=dest(previous[key])
            v=(i+turn)%4
            target=dest(truth(side,fit[side]['objects'][q+5])[j]^int(phase and q%4==2))
            controls=dict(live=k,table=dest(actual[key]),shift=dest(previous[key^1]),clear=None,stale=dest(stale[key]))
            table+=int(k!=controls['table'])
            for m,p in controls.items():
                results[phase][m]['correct']+=int(p==target)
                results[phase][m]['wrong']+=int(p is not None and p!=target)
                results[phase][m]['skip']+=int(p is None)
            if phase and k!=steps[21+q]['destinations'][j]:
                changes.append(q+1)
            cmp=dict(address=key,want=target,choices=controls)
        assert (step['destinations'][j],step['values'][j])==(k,v)
        changed=step['before'][j]!=step['after'][j]
        if i:
            assert steps[i-1]['after'][j]==step['before'][j]
        stats=step['stats'][j]
        if k is None:
            assert stats is None and not changed
        else:
            assert set(stats)=={'m2.','m4.'}
            if i<18:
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
        assert e==dict(k=k,value=v,read=vals,sim=actual,compare=cmp,low=low,invalid=bad,
                       reverse=rev,spill=spill,changed=changed)
        storage+=low+bad+int(rev)+spill+int(actual!=vals)
        previous=vals
        if i==20:
            stale=vals[:]
    return dict(blocks=results,storage=storage,table=table,changes=changes)


def audit(root):
    fit=read(root/'fit.json')
    prior=read(ROOT.parent/'signature_1296/results/fit.json')
    assert len(fit)==2
    for d,m in enumerate(prior['models']):
        case=prior['cases'][d*2]
        seq=[case['support']]+case['pool']+case['test']
        bits=[[int(v>0) for v in r] for r in m['logits'][:17]]
        assert fit[d]==dict(objects=seq,bits=bits,teach=[0,4,2],later=[3,4])
        assert [int(''.join(map(str,x)),2) for x in bits]==[15,15,3,5,1]+[5,15,1,3]*3
        assert all(truth(d,x)[:4]==z for x,z in zip(seq,bits))
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    groups={}
    checks={}
    slots=[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35],
           [19,24,34],[19,24,35],[16,24,34],[18,24,34],[17,24,34],[19,26,35],[19,25,35],[19,27,35]]
    for turn,seed in enumerate(('282000','283000')):
        data=read(root/(seed+'.json.gz'))
        assert data['items']==(slots[::-1] if turn else slots)+[[17,25,34],[17,25,35]]
        assert len(data['groups'])==2 and data['weights'] and data['seed']==int(seed)
        for d,batch in enumerate(data['groups']):
            key=seed+'/'+str(d)+'/'
            for j in range(8):
                name=key+str(j)
                groups[name]=verify(fit,d,turn,j,batch['steps'],rows[name])
            gs=[groups[key+str(j)] for j in range(8)]
            checks[key+'storage']=sum(g['storage']+g['table'] for g in gs)==0
            checks[key+'forward']=all(g['blocks'][0]['live']['correct']==9 and g['blocks'][0]['live']['skip']==3 for g in gs)
            checks[key+'return']=all(g['changes']==list(range(1,13,2)) and g['blocks'][1]['live']['correct']==12 for g in gs)
            def wins(i,m):
                return sum(g['blocks'][i]['live']['correct']-g['blocks'][i][m]['correct'] for g in gs)>0
            checks[key+'gain']=all(wins(i,m) for i in range(2) for m in ('shift','clear')) and wins(1,'stale')
    assert set(rows)==set(groups)
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified addresses, labels, interventions and bidirectional transfer.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
