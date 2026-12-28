"""Check every intervention against an independent primal fit."""
from pathlib import Path
from collections import Counter
from itertools import product
import sys
import re
import numpy as np
from train import ROOT,read


def tokens(text,stem,width):
    s='^'+text.replace(stem,'@')+'$'
    return Counter(s[i:j] for i in range(len(s)) for j in range(i+1,min(len(s),i+width)+1))




def describe(a,b):
    x,y=[z.replace(stem,'@') for z,stem in [(a['span'],a['stem']),(b['span'],b['stem'])]]
    xgrams,ygrams=tokens(x,'@',3),tokens(y,'@',3)
    for counter in (xgrams,ygrams):
        for k in list(counter):
            if '^' in k or '$' in k:
                del counter[k]
    vocab=set(xgrams)|set(ygrams)
    g,h=[[r[z] for z in vocab] for r in (xgrams,ygrams)]
    cosine=sum(k*l for k,l in zip(g,h))/(sum(k*k for k in g)*sum(l*l for l in h))**.5
    tab=[[0]*(1+len(y)) for _ in range(len(x)+1)]
    for i,k in enumerate(x,1):
        for j,l in enumerate(y,1):
            tab[i][j]=max(tab[i-1][j],tab[i][j-1],tab[i-1][j-1]+int(k==l))
    small,large=sorted((len(x),len(y)))
    v=tab[-1][-1]
    m,n=x.count('@'),y.count('@')
    return [cosine,1,small/large,v/small,v/large,x[0]==y[0],x[-1]==y[-1],m==n,
            x[:2]==y[:2],x[-2:]==y[-2:],(x[0]=='@')==(y[0]=='@'),(x[-1]=='@')==(y[-1]=='@'),
            abs(m-n)/max(1,m,n)]


def check_model(examples,model):
    rows=[dict(span=x,stem=k) for x,k,_ in examples]
    x=[]
    y=[]
    for i,a in enumerate(rows):
        for j,b in enumerate(rows):
            if i//12!=j//12:
                x.append(describe(a,b))
                y.append(1 if i%12==j%12 else -1)
    x,y=np.array(x,float),np.array(y)
    assert model['size']==len(x)==1728 and model['positive']==int((y==1).sum())==144
    weight=np.array([11 if k==1 else 1 for k in y])
    w=np.array(model['w'])
    assert max(abs(x.T@(weight*(x@w-y))+w))<1e-7
    assert int(((x@w>0)!=(y==1)).sum())==model['trainErrors']
    losses=[(sum(weight[(x[:,0]>=v)!=(y==1)]),v) for v in set(x[:,0])]
    assert model['cut']==min(losses)[1]
    assert model['cosErrors']==int(((x[:,0]>=model['cut'])!=(y==1)).sum())


def check_match(task,model):
    assert len(task['pairs'])==34
    for r,p in zip(task['rows'],task['pairs']):
        matrix=np.array([describe(r,s) for s in task['asked']])
        for name,source,v,limit in [('learned','raw',matrix@model['w'],0),('simple','cos',matrix[:,0],model['cut'])]:
            assert np.allclose(p[source],v,rtol=0,atol=1e-10)
            hit=max(v)>limit if name=='learned' else max(v)>=limit
            assert p[name]==(int(v[1]>v[0]) if hit and abs(v[0]-v[1])>1e-10 else None)


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    parent=read(ROOT.parent/'crossover_1292/results/fit.json')
    examples=read(ROOT.parent/'selector_1289/results/fit.json')['examples']
    methods=['live','table','cosine','global','flipA','flipB','frozen']
    check_model(examples,fit['model'])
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
    verified={}
    for turn,seed in enumerate(('282000','283000')):
        data=read(root/(seed+'.json.gz'))
        assert data['items']==[[19,26,34],[19,25,35],[18,25,35],[16,24,34]]
        assert len(data['groups'])==1 and data['weights']
        for task,case in enumerate(fit[seed]):
            check_match(case,fit['model'])
            seq=case['rows']
            assert len(seq)==34 and seq[-2:]==case['asked']
            if task==0:
                assert [r['span'] for r in case['asked']]==['趁机器停止时','等雨停止后按“停止”栏提示立即停止']
                assert [r['text'] for r in seq[:32]]==[r['text'] for r in parent[seed]['rows'][:32]]
                family=[set(),set()]
                for q,r in enumerate(seq,1):
                    f=r['span']
                    assert f in labels|opposite
                    role={}
                    for s in r['text'][:-1].split('，'):
                        m,b=re.fullmatch('这项([要别])'+re.escape(f)+'跳过(上回查实的方位|现在推断的方向)',s).groups()
                        role[m]=int(b.startswith('现在'))
                    assert r['options']==[role['别'],role['要']] and len(set(role.values()))==2
                    if f.startswith('趁'):
                        family[0].add(q)
                    if f.startswith('等') and '后按“' in f and f.endswith(r['stem']):
                        family[1].add(q)
                assert family==[{1,8,30,33},{2,9,26,34}]
            else:
                assert [r['span'] for r in case['asked']]==['◆ab○→','△gx○→[○]↑○']
                assert all(r['options']==[turn,1-turn] and r['stem']=='○' for r in seq)
                family=[{i for i,r in enumerate(seq,1) if re.fullmatch(pattern,r['span'])}
                        for pattern in ('◆[a-z]{1,3}○→[+]?',r'△[a-z]{1,3}○→\[○\]↑○')]
                assert family==[{2,10,23,33},{5,15,28,34}]
            transfer=(family[0]|family[1])-{33,34}
            controls=set(range(1,33))-transfer
            codes=list(product([0,1],repeat=2))
            fitted={}
            for pair in codes+[()]:
                training=examples+[[r['span'],r['stem'],v] for r,v in zip(case['asked'],pair)]
                x=[tokens(w,k,3) for w,k,y in training]
                y=np.array([2*b-1 for s,k,b in training])
                names=sorted(set().union(*x))
                mat=lambda items:np.array([[r[k] for k in names] for r in items],float)
                z=mat(x)
                w=np.linalg.solve(z.T@z+np.eye(len(names)),z.T@y)
                scores=mat([tokens(r['span'],r['stem'],3) for r in seq])@w
                assert min(abs(scores[:-2]))>1e-10
                pred=[int(s>0) for s in scores]
                if pair:
                    pred[-2:]=pair
                fitted[pair]=[2+r['options'][p] for r,p in zip(seq,pred)]
            for ii,lesson in enumerate(codes):
                j0=4*task+ii
                start=tuple(1-v for v in lesson)
                batch=data['groups'][j0//8]
                j=j0%8
                assert len(batch['steps'])==40 and batch['cells'][j]==[list(start),list(lesson)]
                name=seed+'/'+str(j0)
                actual=[]
                truth=[]
                last=[]
                miss={k:[] for k in methods}
                changes={k:[] for k in methods}
                count={k:0 for k in ('storage','feedback','collateral','uncovered','constraints','reverse','wrong')}
                for i,e in enumerate(batch['steps']):
                    ans=None
                    routes=None
                    k=e['destinations'][j]
                    if i<4:
                        want=i
                        value=(list(start)+[(2+turn)%4,(3+turn)%4])[i]
                        assert k==want
                        actual.append(value)
                        truth.append(value)
                    elif i<6:
                        want=i-4
                        assert k==want
                        value=lesson[k]
                        ans=case['asked'][k]['options'][value]
                        actual[k]=truth[k]=value
                    else:
                        q=i-5
                        value=([1,3,2,0,3,1,2,1,0,3][(q-1)%10]+turn)%4
                        r=seq[q-1]
                        frozen=int(r['span'] in opposite) if task==0 else r['span'].count('→')%2
                        bit=lesson[0] if q in family[0] else lesson[1] if q in family[1] else frozen
                        want=2+r['options'][bit]
                        u,v=last[:2]
                        base=fitted[()][q-1] if task==0 else 2+r['options'][frozen]
                        routes=dict(frozen=base)
                        for method,code in [('live',(u,v)),('table',lesson),('flipA',(1-u,v)),('flipB',(u,1-v)),('cosine',(u,v))]:
                            index=case['pairs'][q-1]['simple' if method=='cosine' else 'learned']
                            routes[method]=base if index is None else 2+r['options'][code[index]]
                        routes['global']=fitted[(u,v)][q-1]
                        assert k==routes['live']
                        actual[k]=value
                        truth[want]=value
                        for m,addr in routes.items():
                            if addr!=want:
                                miss[m].append(q)
                            if addr!=k:
                                changes[m].append(q)
                    assert e['answers'][j]==ans and e['values'][j]==value and e['variants'][j]==routes
                    if i:
                        assert batch['steps'][i-1]['after'][j]==e['before'][j]
                    change=e['before'][j]!=e['after'][j]
                    assert set(e['stats'][j])=={'m2.','m4.'}
                    n=len(actual)
                    r=e['reads'][j]
                    values=[max(range(4),key=lambda c:a[c]+b[c]) for a,b in r['score'][:n]]
                    spill=[m for m,z in enumerate(last) if m!=k and z!=values[m]]
                    low=[m for m in range(n) if np.mean(r['coverage'][m])<=.99]
                    bad=sum(z['rank']!=n or max(z['current'],z['spill'])>1e-6 for z in e['stats'][j].values())
                    ok=r['reverse'][:n]==values and max(r['scoreGap'],r['coverGap'])<=1e-6
                    assert rows[name]['events'][i]==dict(routes=routes,chosen=k,want=want,target=truth,pred=values,
                        sim=actual,value=value,low=low,invalid=bad,mutated=change,leakage=spill,reversedOK=ok)
                    count['storage']+=sum(a!=b for a,b in zip(values,actual))
                    count['uncovered']+=len(low)
                    count['constraints']+=bad
                    count['reverse']+=int(not ok)
                    count['collateral']+=len(spill)
                    if i>=5:
                        count['feedback']+=int(values[:2]!=truth[:2])
                    if i>=6:
                        count['wrong']+=sum(a!=b for a,b in zip(values[2:],truth[2:]))
                    last=values
                verified[name]=dict(miss=miss,changes=changes,**count)
            group=seed+'/'+str(task)+'/'
            gs=[verified[seed+'/'+str(i+task*4)] for i in range(4)]
            checks[group+'storage']=all(not sum(g[k] for k in count if k!='wrong') for g in gs)
            checks[group+'table']=all(not g['changes']['table'] and not g['changes']['live'] for g in gs)
            checks[group+'recall']=all(max(g['miss']['live']+[0])<=32 for g in gs)
            checks[group+'transfer']=min(len(transfer-set(g['miss']['live'])) for g in gs)>=5
            checks[group+'retain']=all(set(g['miss']['live'])&controls<=set(g['miss']['frozen']) for g in gs)
            checks[group+'scope']=all([set(g['changes'][k]) for k in ('flipA','flipB')]==family for g in gs)
            errs=lambda name:sum(q<=32 for g in gs for q in g['miss'][name])
            checks[group+'gain']=errs('live')<=errs('cosine') and errs('live')<errs('frozen')
            if not task:
                checks[group+'global']=errs('live')<errs('global')
    assert verified==doc['groups'] and set(rows)==set(verified)
    assert doc['checks']==checks and doc['keep']==all(checks.values())
    print('Verified frame comparisons, interventions and both routing tasks.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
