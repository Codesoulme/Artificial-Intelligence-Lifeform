"""Rebuild roles from text, then replay the fast read -> routing -> write path."""
from pathlib import Path
from collections import Counter
import sys
import re
import math
import numpy as np
from train import ROOT,read,parent


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    arms=['oracle','frozen','sentence','table','swap','noise0','noise1','memory']
    head=parent('fit.json')['extended/normal']
    checks={}
    for turn,seed in enumerate(('282000','283000')):
        data=read(root/(seed+'.json.gz'))
        assert len(data['steps'])==22 and data['arms']==arms and len(fit[seed])==12
        assert data['items']==[[19,26,34],[19,25,35],[18,25,35],[16,24,34]]
        assert data['bytes']==131072 and data['weights']
        ref=['等车停止后','停止'][::1-2*turn]
        spans=ref+['等车停止后','停止','等雨停止后','立即停止','等车停稳后','暂时停止',
                   '在车停止以后','等车停止后立即停止','等工作停止后','当场停止']
        invert_words={'停止','立即停止','暂时停止','等车停止后立即停止','当场停止'}
        def vector(w):
            return Counter(w)+Counter(a+b for a,b in zip(w,w[1:]))
        def cos(w,l):
            a,b=vector(w),vector(l)
            keys=set(a)|set(b)
            x,y=np.array([[z[k] for k in keys] for z in (a,b)])
            return float(x@y)/(np.linalg.norm(x)*np.linalg.norm(y))
        intended=[]
        for i,(r,w) in enumerate(zip(fit[seed],spans)):
            verb='说' if i<2 else '跳过'
            pair={}
            for s in r['text'][:-1].split('，'):
                match=re.fullmatch('这项([要别])'+w+verb+'(上回查实的方位|现在推断的方向)',s)
                mark,body=match.groups()
                label=int(body.startswith('现在'))
                feat=np.array([s[1:].count(c) for c in head['alphabet']]+[1])
                assert label==int(np.argmax(feat@np.array(head['models']['gate']['w'])))
                pair[mark]=label
            assert set(pair.values())=={0,1}
            options=[pair['要'],pair['别']][::1 if i<2 else -1]
            intended.append(options[int(w in invert_words)])
            sims=[cos(w,u) for u in ref]
            assert np.allclose(sims,r['similarity'],rtol=0,atol=1e-12)
            assert r['span']==w and r['options']==options and r['slot']==int(np.argmax(sims)) and sims[0]!=sims[1]
        assert len(set(r['text'] for r in fit[seed]))==12
        for j,arm in enumerate(arms):
            name=seed+'/'+arm
            g=doc['groups'][name]
            actual={}
            gold={}
            last=[]
            count=Counter()
            damaged=[]
            errs=[]
            content=[]
            feedback=[]
            for t,e in enumerate(data['steps']):
                k=e['destinations'][j]
                ans=None
                if t in [0,1,10,11]:
                    correct=expected_key=t%2
                    ideal=int(spans[correct] in invert_words)
                    ans=intended[correct]==0
                    if t<2 and arm=='noise'+str(t):
                        ans=not ans
                    value=int(not ans)
                elif t<4:
                    ideal=value=(t+turn)%4
                    correct=expected_key=t
                else:
                    q=t-4 if t<10 else t-12
                    ideal=value=([1,3,2,0,3,1,2,1,0,3][q]+turn)%4
                    correct=2+intended[q+2]
                    rec=fit[seed][q+2]
                    key=rec['slot']
                    if arm=='oracle':
                        expected_key=correct
                    elif arm=='sentence':
                        expected_key=None
                    elif arm=='frozen':
                        expected_key=None if rec['frozen']==2 else rec['frozen']+2
                    else:
                        bit=actual[key] if arm=='table' else last[1-key if arm=='swap' else key]
                        expected_key=2+rec['options'][bit]
                    errs.append(k!=correct)
                assert e['answers'][j]==ans and e['values'][j]==value and k==expected_key
                if t:
                    assert data['steps'][t-1]['after'][j]==e['before'][j]
                change=e['before'][j]!=e['after'][j]
                if k is None:
                    assert e['stats'][j] is None and not change
                else:
                    actual[k]=value
                    assert set(e['stats'][j])=={'m2.','m4.'}
                if correct is not None:
                    gold[correct]=ideal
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
                    sim=sim,value=value,low=low,invalid=bad,mutated=change,leakage=spill,reversedOK=reverse)
                count['storage']+=sum(values[i]!=actual[i] for i in range(n))
                count['uncovered']+=len(low)
                count['constraints']+=bad
                count['reverse']+=int(not reverse)
                count['collateral']+=len(spill)
                last=values
                content.append(sum(v!=u for v,u in zip(values[2:],expected[2:])))
                feedback.append(sum(v!=u for v,u in zip(values[:2],expected[:2])))
                if t>=4 and t not in (10,11):
                    count['wrote']+=int(k is not None)
                    if k!=correct:
                        count['lost' if k is None else 'stray' if correct is None else 'misroute']+=1
                    count['wrong']+=sum(x!=y for x,y in zip(values,expected))
                    if values!=expected:
                        damaged.append(len(errs))
            assert all(g[c]==count[c] for c in ['storage','uncovered','ghost','constraints','reverse','collateral',
                                                'wrote','lost','stray','misroute','wrong'])
            assert g['damaged']==damaged and g['restored']==(last==rows[name]['events'][3]['pred'])
            for key,part in [('first',errs[:6]),('retry',errs[6:12]),('hard',errs[12:])]:
                assert g[key]==[i for i,v in enumerate(part,1) if v]
            assert g['contentErrors']==content and g['feedbackErrors']==feedback
            assert g['same']==(data['steps'][3]['after'][j]==data['steps'][-1]['after'][j])
            checks[name]=not sum(count[k] for k in ['storage','uncovered','ghost','constraints','reverse','collateral'])
            if arm in ('oracle','memory'):
                checks[name]&=not (damaged or count['lost'] or count['stray'] or count['misroute'])
        group=lambda arm:doc['groups'][seed+'/'+arm]
        checks[seed+'/match']=all(e['destinations'][3]==e['destinations'][7] for e in data['steps'])
        checks[seed+'/gain']=min(len(group(a)['first']) for a in arms[1:3]+['swap'])>len(group('memory')['first'])
        checks[seed+'/repair']=all(bool(group(a)['first']) and not group(a)['retry'] and
                max(group(a)['feedbackErrors'][11:])==group(a)['contentErrors'][17]==0 for a in arms[5:7])
    assert set(rows)==set(doc['groups'])=={s+'/'+a for s in fit for a in arms}
    assert doc['checks']==checks and doc['keep']==all(checks.values())
    print('Checked polarity updates, content, readouts and feedback perturbations.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
