"""Independent event replay using the record of successful writes."""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from train import ROOT,read


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    source=read(ROOT.parent/'livewrite_1285/results/fit.json')
    arms=['oracle','explicit','silent','blind','global','value','fallback','revision']
    timeline=[8,-1,11,10,-3,8,10,-6,11,12,12,-9,8,10,-13,12,11,-17,10,12,8,-21,-1,
              8,11,-25,-24,-25,3,8,8,-31,-30]
    numbers=[2,2,3,0,3,1,2,1,0,1,3,0,0,2,0,2,1,1,0,3,1,1,2,2,1,1,2,1,0,0,3,3,0]
    semantics={3:None,8:0,10:0,11:1,12:1}
    checks={}
    for turn,seed in enumerate(('282000','283000')):
        data=read(root/(seed+'.json.gz'))
        assert len(data['steps'])==37 and len(fit[seed])==33 and data['arms']==arms
        assert data['items']==[[19,26,34],[19,25,35],[18,25,35],[16,24,34]]
        assert data['bytes']==131072 and data['weights']
        labels=[(v+turn)%4 for v in [0,1,2,3]+numbers]
        for tick,code in enumerate(timeline,1):
            item=fit[seed][tick-1]
            if code>0:
                rec=source[seed][code-1]
                assert item==dict(prompt=code,text=rec['text'],value=labels[tick+3],
                                 shared=rec['choices']['shared'],contains=rec['choices']['contains'])
                assert (item['shared']!=item['contains'])==(code in (8,11))
            else:
                assert item==dict(value=labels[tick+3],reply=-code)
                assert labels[tick+3]==labels[3-code]
        for j,arm in enumerate(arms):
            name=seed+'/'+arm
            g=doc['groups'][name]
            actual={}
            gold={}
            last=[]
            count=Counter()
            damaged=[]
            unsafe=[]
            history=[]
            log={}
            for t,e in enumerate(data['steps']):
                assert e['value']==labels[t]
                k=e['destinations'][j]
                tick=t-3
                answer=None
                if t<4:
                    correct=expected_key=t
                    why='init'
                else:
                    code=timeline[tick-1]
                    correct=expected_key=None
                    if code>0:
                        if arm=='oracle' or code not in (8,11):
                            correct=expected_key=semantics[code]
                            why='given' if arm=='oracle' else 'agree'
                        elif arm=='silent':
                            why='skip'
                        else:
                            direct=arm=='explicit' or (arm=='fallback' and last[0]==last[1])
                            log[tick]=(last[:2],direct)
                            why='ask-target' if direct else 'ask-value'
                            count['asked']+=1
                            count['direct']+=int(direct)
                    else:
                        ref=-code
                        target=semantics[timeline[ref-1]]
                        if arm!='oracle' and (tick in [2,5,26,27,32] or
                                               tick==18 and arm in ('explicit','fallback')):
                            correct=target
                        if ref not in log:
                            why='inactive'
                        else:
                            old,direct=log.pop(ref)
                            if ref==21:
                                why='missing'
                            else:
                                answer=target==0 or (not direct and old[0]==old[1])
                                intervening=[addr for when,addr in history if when>ref]
                                obsolete=target in intervening
                                if arm=='blind':
                                    obsolete=False
                                if arm=='value':
                                    obsolete=old[target]!=last[target]
                                if arm=='global':
                                    obsolete=bool(intervening)
                                if not direct and old[0]==old[1]:
                                    why='tie'
                                elif obsolete:
                                    why='stale'
                                    count['expired']+=1
                                else:
                                    why='confirmed'
                                    expected_key=target
                    if k is not None:
                        history.append((tick,k))
                        if tick in [8,12,15,22,23,28,33]:
                            unsafe.append(tick)
                assert k==expected_key and e['decisions'][j]==[k,why,answer]
                if t:
                    assert data['steps'][t-1]['after'][j]==e['before'][j]
                change=e['before'][j]!=e['after'][j]
                if k is None:
                    assert e['stats'][j] is None and not change
                else:
                    actual[k]=labels[t]
                    assert set(e['stats'][j])=={'m2.','m4.'}
                if correct is not None:
                    gold[correct]=labels[t]
                r=e['reads'][j]
                n=len(actual)
                values=[]
                for q in range(n):
                    a,b=r['score'][q]
                    assert len(a)==len(b)==4
                    values.append(max(range(4),key=lambda c:a[c]+b[c]))
                expected=[gold[i] for i in range(n)]
                sim=[actual[i] for i in range(n)]
                spill=[i for i,v in enumerate(last) if i!=k and v!=values[i]]
                low=[i for i in range(n) if np.mean(r['coverage'][i])<=.99]
                bad=sum(z['rank']!=n or z['current']>1e-6 or z['spill']>1e-6 for z in (e['stats'][j] or {}).values())
                reverse=(r['reverse'][:n]==values and r['scoreGap']<=1e-6 and r['coverGap']<=1e-6)
                assert rows[name]['events'][t]==dict(reason=why,chosen=k,want=correct,target=expected,pred=values,
                    sim=sim,value=labels[t],low=low,invalid=bad,mutated=change,leakage=spill,reversedOK=reverse)
                count['storage']+=sum(values[i]!=actual[i] for i in range(n))
                count['uncovered']+=len(low)
                count['constraints']+=bad
                count['reverse']+=int(not reverse)
                count['collateral']+=len(spill)
                last=values
                if t>=4:
                    count['wrote']+=int(k is not None)
                    if k!=correct:
                        count['lost' if k is None else 'stray' if correct is None else 'misroute']+=1
                    count['wrong']+=sum(x!=y for x,y in zip(values,expected))
                    if values!=expected:
                        damaged.append(t-3)
            assert all(g[c]==count[c] for c in ['storage','uncovered','ghost','constraints','reverse','collateral',
                                                'wrote','lost','stray','misroute','wrong'])
            assert not log and g['unsafe']==unsafe
            assert all(g[f]==count[f] for f in ['asked','direct','expired'])
            assert g['damaged']==damaged and g['restored']==(last==labels[:4])
            assert g['same']==(data['steps'][3]['after'][j]==data['steps'][-1]['after'][j])
            checks[name]=not sum(count[k] for k in ['storage','uncovered','ghost','constraints','reverse','collateral'])
            if arm in ('oracle','revision','explicit','fallback'):
                checks[name]&=not (damaged or count['lost'] or count['stray'] or count['misroute'])
        checks[seed+'/contrast']=all(doc['groups'][seed+'/'+a]['wrong']>doc['groups'][seed+'/revision']['wrong']
                                     for a in ('silent','blind','value','global'))
    assert set(rows)==set(doc['groups'])=={s for s in checks if not s.endswith('/contrast')}
    assert doc['checks']==checks and doc['keep']==all(checks.values())
    print('Checked routes, signatures, grant boundaries, recovery and all four readouts.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
