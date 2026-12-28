"""Independent reconstruction of inquiries, possible responses, decisions and coverage."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
from math import log1p,exp
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from condition_1273.audit import load,source,conditions,answer

WORLDS=['native','cross','exclude']
POLICIES=['active','first','none','wide','partial']


def reconstruct(training,params):
    masks=conditions()
    weights=[[log1p(exp(x)) for x in w[16:18]] for w,a in params]
    seed=282000 if training else 283000
    for layout in ([35] if training else [34,35]):
        doc=source('offset_1272',f'{seed}-c{layout}.json.gz')
        old=doc['questions'][:6]
        inputs=doc['questions'][6:24]
        additional=sorted(set(product(range(16,20),range(24,28),[34,35]))-set(map(tuple,old+inputs)))
        assert len(additional)==8
        for j in ([0,1] if training else [2,3]):
            bank={}
            for t,e in enumerate(doc['rows'][j]['steps'],1):
                bank[e['item']]=e['receipt']
                points={}
                for k in bank:
                    if sum(e['read']['coverage'][k+6])/2<=.99:
                        continue
                    a,b=e['read']['score'][k+6]
                    points[k]=[max(range(4),key=lambda l:u*a[l]+v*b[l]) for u,v in weights]
                for pos,(x,y,c) in enumerate(old if training else old+additional):
                    key=f'{layout}-{j}-{t:02}-{pos:02}'
                    native=2*(y-24) if c==34 else 2*(x-16)+1
                    other=2*(x-16)+1 if c==34 else 2*(y-24)
                    def result(group,exclude=False):
                        slots=[i for i in bank if i//3==group and not (exclude and inputs[i][:2]==[x,y])]
                        missing=set(range(4))-{bank[i] for i in slots}
                        if len(slots)==3 and len(missing)==1:
                            return missing.pop()
                    gold=[result(native),result(other),result(other,True)]
                    scores={str(i+1):{} for i in range(2)}
                    rel={k:4*(u==x)+2*(v==y)+(d==c) for k,(u,v,d) in enumerate(inputs)}
                    for r,allowed in masks.items():
                        counts=[[0]*4 for _ in params]
                        for k,val in points.items():
                            if rel[k] in allowed:
                                for i,label in enumerate(val):
                                    counts[i][label]+=1
                        for i,(w,head) in enumerate(params):
                            scores[str(i+1)][r]=answer(counts[i],w,head)
                    yield key,str(c),gold,scores


def audit(root):
    fit=load(root/'fit.json')
    data=load(root/'decisions.json.gz')
    report=load(root/'score.json')
    previous=source('condition_1273','fit.json')
    frozen=source('reader_1269','fit.json')['models']
    binary=source('split_1271','fit.json')
    params=[(frozen['joint'+n]['weights'],binary['hard'+n]['full']['coef']) for n in ('1','2')]
    inquiries=defaultdict(list)
    for k,cue,targets,results in reconstruct(True,params):
        inquiries[cue].append((k,targets,results))
    prior={}
    policies={}
    for n,cue in product(('1','2'),('34','35')):
        rows=inquiries[cue]
        assert len(rows)==216
        item=fit[n][cue]
        valid=set()
        for d in previous[n].values():
            valid.update(d[cue]['long']+d[cue]['short'])
        prior[n,cue]=sorted(valid)
        for branch,rules in [('small',sorted(valid)),('wide',sorted(conditions()))]:
            record=item[branch]
            matrix=[[out[n][r] for r in rules] for _,_,out in rows]
            sizes=[sorted(Counter(v).values(),reverse=True) for v in matrix]
            idx=min((s[0],sum(a**2 for a in s),i) for i,s in enumerate(sizes))[2]
            assert record==dict(keys=[k for k,_,_ in rows],rules=rules,index=idx,matrix=matrix)
            for w,world in enumerate(WORLDS):
                for mode in (['wide'] if branch=='wide' else ['first','none','partial','active']):
                    selected=0 if mode=='first' else idx
                    reply=rows[selected][1][w]
                    got=mode!='none' and (mode!='partial' or reply is not None)
                    kept=[r for r,v in zip(rules,matrix[selected],strict=True) if not got or v==reply]
                    state=item['states'][world][mode]
                    assert state==dict(asked=None if mode=='none' else selected,reply=reply if got else None,
                                       received=got,kept=kept)
                    policies[n,cue,world,mode]=kept
    covered=set()
    groups=defaultdict(Counter)
    incompatible=defaultdict(set)
    for key,cue,targets,scores in reconstruct(False,params):
        assert key not in covered
        covered.add(key)
        row=data[key]
        assert row['cue']==cue and row['truth']==dict(zip(WORLDS,targets,strict=True))
        layout=key[:2]
        kind='old' if int(key[-2:])<6 else 'extra'
        for n in ('1','2'):
            assert scores[n]==row[n]['votes']
            for world,y in zip(WORLDS,targets,strict=True):
                for r in prior[n,cue]:
                    if scores[n][r]!=y:
                        incompatible[n,cue,world].add(r)
                for mode in POLICIES:
                    possible={scores[n][r] for r in policies[n,cue,world,mode]}
                    defined=len(possible)==1
                    decision=possible.pop() if defined else None
                    assert row[n][world][mode]==[decision,defined]
                    for tag in ['all',layout,kind,layout+'-'+kind]:
                        v=groups[f'{n}/{cue}/{world}/{mode}/{tag}']
                        v['n']+=1
                        v['answerable']+=y is not None
                        v['wrong']+=y!=decision
                        v['false']+=y!=decision and decision is not None
                        v['unresolved']+=not defined
                        v['unsafe']+=not defined and decision is not None
    assert len(data)==len(covered)==2016
    checks={}
    uniform={}
    for n,cue in prior:
        good=[]
        for i,(_,targets,out) in enumerate(inquiries[cue]):
            works=True
            for task,y in zip(WORLDS,targets,strict=True):
                possible=[r for r in prior[n,cue] if out[n][r]==y]
                if not possible or any(r in incompatible[n,cue,task] for r in possible):
                    works=False
            if works:
                good.append(i)
        name=n+'/'+cue
        uniform[name]=dict(success=good,n=len(inquiries[cue]))
        ok=fit[n][cue]['small']['index'] in good
        for mode in POLICIES:
            v=[groups[f'{name}/{w}/{mode}/all'] for w in WORLDS]
            if mode=='active':
                ok=ok and all(z['n']==1008 and not (z['wrong'] or z['unresolved']) for z in v)
            if mode in ('first','none'):
                ok=ok and any(z['wrong'] for z in v) and not any(z['unsafe'] for z in v)
        checks[name]=ok
    assert report==dict(groups=groups,uniform=uniform,checks=checks,keep=all(checks.values()))
    print('Recomputed hypotheses, queries, feedback, held-back decisions and all possible one-question choices.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
