"""Independent primal fits and answer replay, including all possible question pairs."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import random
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
    arms=['oracle','frozen','random','batch','early','exact','inverted','online']
    prev=read(ROOT.parent/'inquiry_1290/results/fit.json')
    examples=read(ROOT.parent/'selector_1289/results/fit.json')['examples']
    threshold=prev['calibration']['threshold']
    assert fit['threshold']==threshold
    labels={'等车停止后','在车停止以后','在“停止”栏旁等车停止后','等车停止后按“停止”栏样式',
            '等车停稳后','等车停止后在广播里','等雨停止后','等车辆完全停止以后再','趁车辆停止时','等工作停止后'}
    opposite={'在“等车停止后”栏旁立即停止','暂时停止','等车停止后立即停止','等车停止后停止公开',
              '当场停止','立即停止','等车停止后按“停止”栏要求立即停止','停止','停止在车里','停止按“等车停止后”栏样式'}
    opposite.update(['等列车停止后按“停止”栏要求马上停止','立即停止公开','停止按“等车停止后”项提示',
                     '等车停止后尽快停止','在“停止”栏下立即停止','等雨停止后按“停止”栏提示立即停止',
                     '等列车停止后按“停止”栏提示立刻停止','停止按“等雨停止后”项要求','马上停止私下',
                     '等雨停止后尽快停止','等机器停止后按“停止”项要求尽快停止','在“等列车停止后”项下停止'])
    labels.update(['趁机器停止时','等风停止后再','按“停止”项指示等车停止后','在车辆停止期间',
                   '趁列车停止时公开','等机器停止后按“停止”项指示','趁风停止时','等雨停止后按“停止”项提示',
                   '在列车停止期间','依照“停止”栏指示等风停止后','趁汽车停止时私下','待车辆停止之后再'])
    opposite.update(['等通知撤销后按“撤销”项要求立即撤销','叫停按“等施工叫停后”栏提示','马上撤销公开',
                     '等项目叫停后尽快叫停','等施工叫停后按“叫停”项提示立即叫停','撤销按“等通告撤销后”项提示'])
    labels.update(['趁施工叫停时','在通告撤销期间','在“叫停”栏旁等项目叫停后',
                   '趁通告撤销时私下','等通告撤销之后再','在项目叫停期间'])
    checks={}
    for turn,seed in enumerate(('282000','283000')):
        data=read(root/(seed+'.json.gz'))
        assert len(data['steps'])==64 and data['arms']==arms
        assert data['items']==[[19,26,34],[19,25,35],[18,25,35],[16,24,34]]
        assert data['bytes']==131072 and data['weights']
        case=fit[seed]
        seq=case['rows']
        order=[1,1,9,3,10,0,4,11,5,2,7,8,6,11][::1-2*turn]
        assert case['order']==order and len(seq)==46
        assert seq[:14]==[dict(prev[seed]['rows'][k],stem='停止') for k in order]
        assert seq[26:]==[dict(r,stem='停止') for r in prev[seed]['rows'][24:]]
        assert set(r['stem'] for r in seq[14:26])=={'叫停','撤销'}
        assert len(set(r['span'] for r in seq[14:26]))==12
        bits=[]
        vec=[]
        for r in seq:
            f=r['span']
            assert f in labels|opposite
            role={}
            for s in r['text'][:-1].split('，'):
                m,b=re.fullmatch('这项([要别])'+re.escape(f)+'跳过(上回查实的方位|现在推断的方向)',s).groups()
                role[m]=int(b.startswith('现在'))
            assert r['options']==[role['别'],role['要']] and len(set(role.values()))==2
            bits.append(int(f in opposite))
            vec.append(tokens(f,r['stem'],3))
        # Use an independent primal solve for each unique prefix of feedback.
        memo={}
        def predict(prefix,flip):
            key=tuple(prefix),flip
            if key not in memo:
                x=[tokens(w,k,3) for w,k,y in examples]+[vec[i] for i in prefix]
                y=[z for w,k,z in examples]+[bits[i]^flip for i in prefix]
                vocab=sorted(set().union(*x))
                mat=lambda vs:np.asarray([[v[k] for k in vocab] for v in vs],float)
                z=mat(x)
                w=np.linalg.solve(z.T@z+np.eye(len(vocab)),z.T@(2*np.asarray(y)-1))
                memo[key]=mat(vec)@w
            return memo[key]
        def batch(perm):
            def risk(pos):
                r=seq[perm[pos]]
                e,n=prev['calibration']['bins'][2*(r['margin']<=threshold)+int(r['conflict'])]
                return (-(e+1)/(n+2),r['margin'])
            return sorted(range(14),key=risk)[:2]
        def replay(perm,a,plan=()):
            asked=[]
            prefix=[]
            miss=[]
            for q,i in enumerate(perm+list(range(14,46))):
                def estimate():
                    for j in prefix:
                        if seq[j]['span']==seq[i]['span']:
                            return 2*(bits[j]^int(a=='inverted'))-1
                    return predict([] if a=='exact' else prefix,int(a=='inverted'))[i]
                if q<14 and len(asked)<2 and a not in ('oracle','frozen'):
                    if a in ('batch','random'):
                        ask=q in plan
                    elif q-len(asked)==12:
                        ask=True
                    elif a=='early':
                        ask=seq[i]['margin']<=threshold
                    else:
                        def cos(j):
                            vocab=sorted(set(vec[j])|set(vec[i]))
                            u,v=np.asarray([[r[k] for k in vocab] for r in (vec[i],vec[j])],float)
                            return u@v/(np.linalg.norm(u)*np.linalg.norm(v))
                        ask=abs(estimate())<=threshold+1e-10 and all(cos(j)<.7 for j in prefix)
                    if ask:
                        prefix.append(i)
                        asked.append(q)
                if a!='oracle' and (estimate()>0)!=bits[i]:
                    miss.append(q+1)
            return dict(asked=asked,miss=miss)
        perm=list(range(14))
        assert case['batch']==batch(perm)
        assert case['random']==random.Random(1291+int(seed)).sample(perm,2)
        sweep=doc['sims'][seed]
        assert sweep['pairs']==[replay(perm,'random',pair) for pair in combinations(perm,2)]
        gen=random.Random(129103)
        assert len(sweep['orders'])==32
        for trial in sweep['orders']:
            p=gen.sample(perm,14)
            assert trial['perm']==p
            for mode,schedule in [('online',[]),('early',[]),('random',gen.sample(perm,2)),('batch',batch(p))]:
                assert trial[mode]==replay(p,mode,schedule)
        for j,arm in enumerate(arms):
            name=seed+'/'+arm
            g=doc['groups'][name]
            expect=replay(perm,arm,case.get(arm,[]))
            assert expect['asked']==g['asked']==rows[name]['asked']
            assert expect['miss']==g['miss']
            actual={}
            gold={}
            last=[]
            count=Counter()
            damaged=[]
            errs=[]
            for t0,e in enumerate(data['steps']):
                k=e['destinations'][j]
                ans=None
                ask=4<=t0<32 and t0%2==0
                if t0<4:
                    correct=expected_key=t0
                    ideal=value=0 if t0<2 else (t0+turn)%4
                else:
                    q=(t0-4)//2 if t0<32 else t0-18
                    loc=seq[q]['options'][bits[q]]
                    if ask:
                        correct=expected_key=ideal=value=None
                        if q in g['asked']:
                            correct=expected_key=g['asked'].index(q)
                            ans=loc
                            ideal=value=bits[q]
                    else:
                        ideal=value=([1,3,2,0,3,1,2,1,0,3][q%10]+turn)%4
                        correct=2+loc
                        expected_key=2+(loc^int(q+1 in expect['miss']))
                        errs.append(k!=correct)
                assert e['answers'][j]==ans and e['values'][j]==value and k==expected_key
                if t0:
                    assert data['steps'][t0-1]['after'][j]==e['before'][j]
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
                assert rows[name]['events'][t0]==dict(ask=ask,chosen=k,want=correct,target=expected,pred=values,
                    sim=sim,value=value,low=low,invalid=bad,mutated=change,leakage=spill,reversedOK=reverse)
                count['storage']+=sum(values[i]!=actual[i] for i in range(n))
                count['uncovered']+=len(low)
                count['constraints']+=bad
                count['reverse']+=int(not reverse)
                count['collateral']+=len(spill)
                last=values
                if t0>=4 and not ask:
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
            assert [g[k] for k in ('live','transfer','old')]==[sum(errs[:14]),sum(errs[14:26]),sum(errs[26:])]
            assert g['afterBudget']==(sum(errs[g['asked'][-1]+1:14]) if g['asked'] else None)
            if arm=='oracle':
                checks[name]&=not (damaged or any(errs))
            checks[name]&=len(g['asked'])==(0 if arm in ('oracle','frozen') else 2)
        at=lambda a:doc['groups'][seed+'/'+a]
        main,f=at('online'),at('frozen')
        checks[seed+'/stream']=main['live']<f['live'] and main['wrong']<f['wrong']
        checks[seed+'/transfer']=main['transfer']<min(f['transfer'],np.mean([
            len(set(d['miss'])&set(range(15,27))) for d in sweep['pairs']]))
        checks[seed+'/retain']=all(i<=26 or i in f['miss'] for i in main['miss'])
        checks[seed+'/read']=all(len(main['miss'])<len(at(a)['miss']) for a in ['exact','inverted'])
        avg=lambda a:np.mean([len(r[a]['miss']) for r in sweep['orders']])
        checks[seed+'/orders']=avg('online')<avg('random') and avg('online')<=avg('early')
        checks[seed+'/budget']=len(set(order[i] for i in main['asked']))==2
    assert set(rows)==set(doc['groups'])=={s+'/'+a for s in ['282000','283000'] for a in arms}
    assert doc['checks']==checks and doc['keep']==all(checks.values())
    print('Verified causal choices and all stream replays.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
