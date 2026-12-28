"""Reconstruct text routing and check every recorded read and destination."""
from pathlib import Path
from collections import Counter
import re
import sys
import numpy as np
from train import ROOT,read,previous,parent


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    key='normal/AB/nn/say'
    theta=previous('fit.json')[key]['models']['local']
    path=read(ROOT.parent/'grounding_1284/results/fit.json')['paths'][key]
    src=parent('fit.json')['extended/normal']
    arms=['oracle','none','first','raw','exact','contains','shared','agree']
    intended=[0,1,None,0,None,1,0,0,None,0,1,1]

    def choose(s,m):
        clean=re.sub('“[^”]*”','',s)
        parts=re.fullmatch('这项([要别])(.*?)(说|跳过)(.*)',clean)
        mark,raw,verb,body=parts.groups()
        v=Counter(raw)
        v.update(a+b for a,b in zip(raw,raw[1:]))
        w=path['shared'] if m=='shared' else theta
        sign=int(np.sign(1+sum(v[k]*a for k,a in w.items())))
        if m=='exact':
            sign=path['exact'].get(raw,sign)
        elif m=='contains':
            active={a for k,a in path['exact'].items() if k in raw}
            if active:
                sign=active.pop() if len(active)==1 else 0
        return sign*(1 if (mark=='要')==(verb=='说') else -1)

    checks={}
    for turn,seed in enumerate(('282000','283000')):
        data=read(root/(seed+'.json.gz'))
        assert len(data['steps'])==16 and data['arms']==arms and len(set(map(tuple,data['items'])))==4
        assert data['items']==[[19,26,34],[19,25,35],[18,25,35],[16,24,34]]
        assert data['bytes']>0 and data['weights']
        labels=[(v+turn)%4 for v in [0,1,2,3,2,3,0,3,2,1,0,2,3,0,3,1]]
        for i,r in enumerate(fit[seed]):
            u,v=r['text'][:-1].split('，')
            if turn:
                assert '，'.join((v,u))+'。'==fit['282000'][i]['text']
            assert r['value']==labels[i+4]
            assert r['classes']==[int(np.argmax(np.array([s[1:].count(c) for c in src['alphabet']]+[1])
                                           @np.array(src['models']['gate']['w']))) for s in (u,v)]
            computed=dict(first=r['classes'][0],none=2)
            for m in ['raw','exact','contains','shared']:
                pair=choose(u,m),choose(v,m)
                k={(1,-1):0,(-1,1):1}.get(pair,2)
                assert set(r['votes'][m])=={k}
                computed[m]=2 if k==2 else r['classes'][k]
            computed['agree']=computed['shared'] if computed['shared']==computed['contains'] else 2
            assert r['choices']==computed
        assert len(fit[seed])==12
        for j,arm in enumerate(arms):
            name=seed+'/'+arm
            g=doc['groups'][name]
            actual={}
            gold={}
            last=[]
            count=Counter()
            damaged=[]
            for t,e in enumerate(data['steps']):
                assert e['value']==labels[t]
                k=e['destinations'][j]
                correct=t if t<4 else intended[t-4]
                if t<4 or arm=='oracle':
                    assert k==correct
                else:
                    x=fit[seed][t-4]['choices'][arm]
                    assert k==(x if x<2 else None)
                if t:
                    assert data['steps'][t-1]['after'][j]==e['before'][j]
                change=e['before'][j]!=e['after'][j]
                if k is None:
                    assert e['stats'][j] is None and not change
                else:
                    assert change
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
                assert rows[name]['events'][t]==dict(chosen=k,want=correct,target=expected,pred=values,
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
            assert g['damaged']==damaged and g['restored']==(last==labels[:4])
            assert g['same']==(data['steps'][3]['after'][j]==data['steps'][-1]['after'][j])
            checks[name]=not sum(count[k] for k in ['storage','uncovered','ghost','constraints','reverse','collateral'])
            if arm in ('oracle','agree'):
                checks[name]&=not (damaged or count['lost'] or count['stray'] or count['misroute'])
    assert set(rows)==set(doc['groups'])==set(checks)
    assert doc['checks']==checks and doc['keep']==all(checks.values())
    print('Checked routes, signatures, grant boundaries, recovery and all four readouts.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
