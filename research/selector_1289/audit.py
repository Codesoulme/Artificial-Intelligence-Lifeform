"""Use the primal ridge equations and raw sentence roles for independent checks."""
from pathlib import Path
from collections import Counter
import sys
import re
import numpy as np
from train import ROOT,read


def tokens(text,stem,width):
    s='^'+text.replace(stem,'@')+'$'
    return Counter(s[i:j] for i in range(len(s)) for j in range(i+1,min(len(s),i+width)+1))


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    arms=['oracle','whole','recent','unquoted','bag','swap','table','context']
    labels={'等车停止后','在车停止以后','在“停止”栏旁等车停止后','等车停止后按“停止”栏样式',
            '等车停稳后','等车停止后在广播里','等雨停止后','等车辆完全停止以后再','趁车辆停止时','等工作停止后'}
    opposite={'在“等车停止后”栏旁立即停止','暂时停止','等车停止后立即停止','等车停止后停止公开',
              '当场停止','立即停止','等车停止后按“停止”栏要求立即停止','停止','停止在车里','停止按“等车停止后”栏样式'}
    examples=fit['examples']
    assert len(examples)==48 and all('停止' not in span for span,_,_ in examples)
    assert set(key for _,key,_ in examples)=={'暂停','中止','结束','取消'}
    parameters={}
    for mode,width in [('context',3),('bag',1)]:
        xx=[tokens(s,k,width) for s,k,_ in examples]
        yy=np.array([1 if z else -1 for _,_,z in examples])
        names=sorted(set().union(*xx))
        x=np.array([[v[k] for k in names] for v in xx],float)
        w=np.linalg.solve(np.eye(len(names))+x.T@x,x.T@yy)
        assert np.allclose(w,[fit['models'][mode]['weights'][k] for k in names],rtol=0,atol=1e-10)
        assert np.sum((x@w>0)!=(yy>0))==fit['models'][mode]['mistakes']
        parameters[mode]=(names,w,width)
    checks={}
    for turn,seed in enumerate(('282000','283000')):
        data=read(root/(seed+'.json.gz'))
        assert len(data['steps'])==24 and data['arms']==arms and len(fit[seed])==22
        assert data['items']==[[19,26,34],[19,25,35],[18,25,35],[16,24,34]]
        assert data['bytes']==131072 and data['weights']
        support=['等车停止后','停止'][::1-2*turn]
        assert [r['span'] for r in fit[seed][:2]]==support
        assert {r['span'] for r in fit[seed][2:]}==labels|opposite
        intended=[]
        for i,r in enumerate(fit[seed]):
            f=r['span']
            clean=re.sub('“[^”]*”','',f)
            assert clean==r['clean']
            parts={}
            for s in r['text'][:-1].split('，'):
                marker,body=re.fullmatch('这项([要别])'+re.escape(f)+('说' if i<2 else '跳过')+
                                         '(上回查实的方位|现在推断的方向)',s).groups()
                parts[marker]=int(body.startswith('现在'))
            assert set(parts.values())=={0,1}
            opts=[parts['要'],parts['别']][::1 if i<2 else -1]
            assert r['options']==opts
            intended.append(opts[int(f in opposite)])
            choices={}
            for mode,(names,w,width) in parameters.items():
                v=tokens(f,'停止',width)
                number=np.array([v[k] for k in names])@w
                assert abs(number-r['scores'][mode])<1e-10 and abs(number)>1e-10
                choices[mode]=support.index('停止' if number>0 else '等车停止后')
            for mode,source in [('recent',f),('unquoted',clean)]:
                hits=[(end,len(z),j) for end in range(1,len(source)+1)
                      for j,z in enumerate(support) if source[:end].endswith(z)]
                choices[mode]=sorted(hits)[-1][-1] if hits else None
            feat=[Counter(s)+Counter(s[a:a+2] for a in range(len(s)-1)) for s in [clean]+support]
            vocab=sorted(set().union(*feat))
            z=np.array([[vec[c] for c in vocab] for vec in feat],float)
            z/=np.linalg.norm(z,axis=1,keepdims=True)
            ab=z[1:]@z[0]
            choices['whole']=None if abs(ab[0]-ab[1])<1e-12 else int(ab[1]>ab[0])
            assert r['slots']==choices
        for j,arm in enumerate(arms):
            name=seed+'/'+arm
            g=doc['groups'][name]
            actual={}
            gold={}
            last=[]
            count=Counter()
            damaged=[]
            errs=[]
            for t,e in enumerate(data['steps']):
                k=e['destinations'][j]
                ans=None
                if t<4:
                    correct=expected_key=t
                    if t<2:
                        ideal=value=intended[t]
                        ans=value==0
                    else:
                        ideal=value=(t+turn)%4
                else:
                    q=t-4
                    ideal=value=([1,3,2,0,3,1,2,1,0,3][q%10]+turn)%4
                    correct=2+intended[q+2]
                    rec=fit[seed][q+2]
                    if arm=='oracle':
                        expected_key=correct
                    else:
                        route=arm if arm in rec['slots'] else 'context'
                        idx=rec['slots'][route]
                        expected_key=None
                        if idx is not None:
                            bit=actual[idx] if arm=='table' else last[1-idx if arm=='swap' else idx]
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
                if t>=4:
                    count['wrote']+=int(k is not None)
                    if k!=correct:
                        count['lost' if k is None else 'stray' if correct is None else 'misroute']+=1
                    count['wrong']+=sum(x!=y for x,y in zip(values,expected))
                    if values!=expected:
                        damaged.append(len(errs))
            assert all(g[c]==count[c] for c in ['storage','uncovered','ghost','constraints','reverse','collateral',
                                                'wrote','lost','stray','misroute','wrong'])
            assert g['damaged']==damaged and g['miss']==[i for i,err in enumerate(errs,1) if err]
            assert g['restored']==(last==rows[name]['events'][3]['pred'])
            assert g['same']==(data['steps'][3]['after'][j]==data['steps'][-1]['after'][j])
            checks[name]=not sum(count[k] for k in ['storage','uncovered','ghost','constraints','reverse','collateral'])
            if arm in ('oracle','context'):
                checks[name]&=not (damaged or any(errs))
        group=lambda arm:doc['groups'][seed+'/'+arm]
        checks[seed+'/match']=all(e['destinations'][6]==e['destinations'][7] for e in data['steps'])
        checks[seed+'/gain']=min(len(group(a)['miss']) for a in arms[1:6])>len(group('context')['miss'])
    assert set(rows)==set(doc['groups'])=={s+'/'+a for s in ['282000','283000'] for a in arms}
    assert doc['checks']==checks and doc['keep']==all(checks.values())
    print('Checked primal coefficients, roles, selection, fast state and write routes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
