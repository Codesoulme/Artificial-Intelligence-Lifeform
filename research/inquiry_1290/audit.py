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



def primal(labels,spans):
    rows=[tokens(s,k,3) for s,k,y in labels]
    names=sorted(set().union(*rows))
    x=np.array([[r[k] for k in names] for r in rows],float)
    y=np.array([2*z-1 for s,k,z in labels])
    w=np.linalg.solve(np.eye(len(names))+x.T@x,x.T@y)
    allscores=[sum(n*r.get(k,0) for n,k in zip(w,names)) for r in spans]
    assert min(map(abs,allscores))>1e-10
    return [int(x>0) for x in allscores]


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    arms=['oracle','frozen','margin','conflict','random','exact','defer','risk']
    prev=read(ROOT.parent/'selector_1289/results/fit.json')
    def score(w,key,mode):
        f=tokens(w,key,3 if mode=='context' else 1)
        return sum(z*prev['models'][mode]['weights'].get(k,0.) for k,z in sorted(f.items(),key=lambda r:len(r[0])))
    cal=fit['calibration']
    assert {k for _,k,_ in cal['examples']}=={'终止','中断'}
    assert len(cal['examples'])==24
    loss=[]
    for w,k,y in cal['examples']:
        p=score(w,k,'context')
        loss.append((abs(p),int((p>0)!=(score(w,k,'bag')>0)),int((p>0)!=y)))
    t=cal['threshold']
    cost,cut=min((sum(1 if x<=v else 4*z for x,_,z in loss),v) for v in [-1.]+[x for x,_,_ in loss])
    assert (cost,cut)==(cal['cost'],t)
    for i,(e,n) in enumerate(cal['bins']):
        cases=[z for x,c,z in loss if 2*(x<=t)+c==i]
        assert sum(cases)==e and len(cases)==n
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
    checks={}
    for turn,seed in enumerate(('282000','283000')):
        data=read(root/(seed+'.json.gz'))
        assert len(data['steps'])==48 and data['arms']==arms
        assert data['items']==[[19,26,34],[19,25,35],[18,25,35],[16,24,34]]
        assert data['bytes']==131072 and data['weights']
        case=fit[seed]
        seq=case['rows']
        assert case['support']==prev[seed][:2]
        assert [r['text'] for r in seq[24:]]==[r['text'] for r in prev[seed][2:]]
        assert len(seq)==44 and {r['span'] for r in seq}==labels|opposite
        actual_bits=[]
        intended=[]
        for r in seq:
            f=r['span']
            role={}
            for s in r['text'][:-1].split('，'):
                m,b=re.fullmatch('这项([要别])'+re.escape(f)+'跳过(上回查实的方位|现在推断的方向)',s).groups()
                role[m]=int(b.startswith('现在'))
            assert r['options']==[role['别'],role['要']] and len(set(role.values()))==2
            actual_bits.append(int(f in opposite))
            intended.append(role['要'] if f in opposite else role['别'])
            raw=score(f,'停止','context')
            bag=score(f,'停止','bag')
            assert (r['raw'],r['bag'],r['margin'],r['conflict'])==(raw,bag,abs(raw),(bag>0)!=(raw>0))
        ranks=[]
        for i,r in enumerate(seq[:12]):
            e,n=cal['bins'][int(r['conflict'])+2*int(r['margin']<=t)]
            ranks.append((-(e+1)/(n+2),r['margin'],i))
        picks={a:[] for a in arms}
        picks['risk']=picks['exact']=[r[-1] for r in sorted(ranks)[:2]]
        picks['margin']=sorted(range(12),key=lambda i:abs(seq[i]['raw']))[:2]
        picks['conflict']=sorted(range(12),key=lambda i:(-int(seq[i]['conflict']),seq[i]['margin']))[:2]
        picks['random']=random.Random(int(seed)+1290).sample(list(range(12)),2)
        assert picks==case['picks']
        spans=[tokens(r['span'],'停止',3) for r in seq]
        lookup={}
        pairs=doc['pairs'][seed]
        assert len(pairs)==66
        for pair,record in zip(combinations(range(12),2),pairs):
            extra=[[seq[q]['span'],'停止',actual_bits[q]] for q in pair]
            pred=primal(prev['examples']+extra,spans)
            for idx in pair:
                pred[idx]=actual_bits[idx]
            lookup[pair]=pred
            assert record==dict(pair=list(pair),miss=[i for i,u in enumerate(pred) if u!=actual_bits[i]])
        for j,arm in enumerate(arms):
            name=seed+'/'+arm
            g=doc['groups'][name]
            asked=picks[arm]
            assert data['feedback'][j]==[[q,intended[q]] for q in asked]
            policy=[int(r['raw']>0) for r in seq]
            if arm=='defer':
                policy=[None if r['margin']<=t else p for r,p in zip(seq,policy)]
            elif arm=='exact':
                for q in asked:
                    policy[q]=actual_bits[q]
            elif asked:
                policy=lookup[tuple(sorted(asked))]
            assert policy==data['policies'][j]
            actual={}
            gold={}
            last=[]
            count=Counter()
            damaged=[]
            errs=[]
            for t0,e in enumerate(data['steps']):
                k=e['destinations'][j]
                ans=None
                if t0<4:
                    correct=expected_key=t0
                    if t0<2:
                        ideal=value=t0^turn
                        ans=value==0
                    else:
                        ideal=value=(t0+turn)%4
                else:
                    q=t0-4
                    ideal=value=([1,3,2,0,3,1,2,1,0,3][q%10]+turn)%4
                    correct=2+intended[q]
                    expected_key=None
                    if arm=='oracle':
                        expected_key=correct
                    elif policy[q] is not None:
                        expected_key=2+seq[q]['options'][last[policy[q]^turn]]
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
                assert rows[name]['events'][t0]==dict(chosen=k,want=correct,target=expected,pred=values,
                    sim=sim,value=value,low=low,invalid=bad,mutated=change,leakage=spill,reversedOK=reverse)
                count['storage']+=sum(values[i]!=actual[i] for i in range(n))
                count['uncovered']+=len(low)
                count['constraints']+=bad
                count['reverse']+=int(not reverse)
                count['collateral']+=len(spill)
                last=values
                if t0>=4:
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
            assert [g[k] for k in ['pool','novel','old','cost']]==[sum(errs[:12]),sum(errs[12:24]),
                sum(errs[24:]),count['lost']+count['misroute']*4]
            if arm=='oracle':
                checks[name]&=not (damaged or any(errs))
            if arm in ('margin','conflict','risk','random'):
                checks[seed+'/pair-'+arm]=[p!=y for p,y in zip(policy,actual_bits)]==errs
        stat=lambda a:doc['groups'][seed+'/'+a]
        g=stat('risk')
        f=stat('frozen')
        checks[seed+'/retain']=all(i<=24 or i in f['miss'] for i in g['miss'])
        checks[seed+'/novel']=g['novel']<min(f['novel'],np.mean([len(set(r['miss'])&set(range(12,24))) for r in pairs]))
        checks[seed+'/damage']=g['cost']<f['cost'] and g['wrong']<f['wrong']
        checks[seed+'/selection']=len(g['miss'])<=min(len(stat(a)['miss']) for a in ('margin','conflict')) and (
            len(g['miss'])<np.mean([len(r['miss']) for r in pairs]))
    assert set(rows)==set(doc['groups'])=={s+'/'+a for s in ['282000','283000'] for a in arms}
    assert doc['checks']==checks and doc['keep']==all(checks.values())
    print('Verified question choices, all pairs, policies, actual writes and retention.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
