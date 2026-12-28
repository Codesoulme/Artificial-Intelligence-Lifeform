"""Check active partitions by sets, independent forward passes and exact counts."""
from pathlib import Path
from itertools import product
import sys
import numpy as np
from train import ROOT,read


def rule(p):
    return [int(x) for x in f'{p:06b}'[::-1]]


def execute(bits,task):
    x,ops=task
    for op in ops:
        x=bits[2*op:2*op+2][x]
    return x


def parse(rec):
    a,b=rec['text'][:-1].split('出发，依次执行')
    return int(a.startswith('从现在')),tuple('青白赤'.index(c) for c in b.split('、'))


def forward(params,ids,out,method):
    x=np.zeros((len(ids),144))
    for n,(queries,replies) in enumerate(zip(ids,out,strict=True)):
        for i,(q,r) in enumerate(zip(queries,replies,strict=True)):
            if method=='answers':
                x[n,i]=1 if r else -1
            else:
                x[n,q]=1
                if method=='full':
                    x[n,72+q]=1 if r else -1
    a,b,c,d=[np.asarray(v) for v in params]
    assert [v.shape for v in (a,b,c,d)]==[(144,48),(48,),(48,6),(6,)]
    z=np.einsum('ij,kj->ik',x,a.T)+b
    return np.einsum('ij,jk->ik',np.tanh(z),c)+d


def audit(root):
    cfg=read(root/'fit.json')
    train=[p for p in range(64) if len(set((p%4,p//4%4,p//16)))!=3]
    assert cfg==dict(seen=train,seeds=[3761530,4761530],epochs=800,pools=64)
    tasks=[(a,w) for n in [2,3] for a in [0,1] for w in product([0,1,2],repeat=n)]
    masks=[sum(1<<p for p in range(64) if execute(rule(p),q)) for q in tasks]
    def trace(order,p):
        poss=(1<<64)-1
        ids=[]
        answers=[]
        for _ in range(6):
            n=poss.bit_count()
            def gain(q):
                k=(poss&masks[q]).bit_count()
                return min(n-k,k)
            q=max((i for i in order if i not in ids),key=gain)
            a=int(bool(masks[q]&(1<<p)))
            poss&=masks[q] if a else ~masks[q]
            ids.append(q)
            answers.append(a)
        return ids,answers,[j for j in range(64) if poss>>j&1]
    source=ROOT.parent/'ordered_1352/results'
    rows=read(root/'decisions.json.gz')
    data=read(source/'fit.json')
    doc=read(root/'score.json')
    groups={}
    checks={}
    for t,key in enumerate(['282000','283000']):
        model=read(root/(key+'.json.gz'))
        rng=np.random.default_rng(3761530+t*1000000)
        lessons=[]
        replies=[]
        labels=[]
        for _ in range(64):
            order=rng.permutation(72).tolist()
            for p in train:
                ids,answers,_=trace(order,p)
                lessons.append(ids)
                replies.append(answers)
                labels.append(rule(p))
        assert lessons==model['teach'] and replies==model['answers'] and model['labels']==labels
        case=data[key]
        subjects=case['people']
        order=[tasks.index(parse(x)) for x in case['pool']]
        tests=[parse(x) for x in case['test']]
        traces=[trace(order,p) for p in range(64)]
        qs,answers,sets=map(list,zip(*traces))
        raw=read(source/(key+'.json.gz'))['steps'][7]['reads']
        past=[[max(range(4),key=lambda i:u[i]+v[i]) for u,v in r['score'][:6]] for r in raw]
        modes=('full','list','answers','shift')
        for m in modes:
            method='full' if m=='shift' else m
            params=model['learned'][method]
            if method==m:
                pred=forward(params,lessons,replies,m)
                assert int(((pred>0)==labels).sum())==model['stats'][m]
            target=answers if m!='shift' else [z[1:]+z[:1] for z in answers]
            score=forward(params,qs,target,method)
            assert np.allclose(score,model['scores'][m],atol=1e-10,rtol=0)
        assert np.allclose(forward(model['learned']['full'],[qs[j] for j in subjects],past,'full'),
                           model['replay'],atol=1e-10,rtol=0)
        assert len(rows[key])==64
        for p,r in enumerate(rows[key]):
            guesses={m:[int(z>0) for z in model['scores'][m][p]] for m in modes}
            choices={m:[execute(g,x) for x in tests] for m,g in guesses.items()}
            available=[{execute(rule(i),x) for i in sets[p]} for x in tests]
            choices['exact']=[u.pop() if len(u)==1 else -1 for u in available]
            replay=None
            if p in subjects:
                j=subjects.index(p)
                replay=dict(answer=past[j],guess=[int(z>0) for z in model['replay'][j]])
            assert r==dict(gold=rule(p),want=[execute(rule(p),x) for x in tests],ids=qs[p],
                         answers=answers[p],guesses=guesses,choices=choices,replay=replay)
        for tag in ('seen','new'):
            k=key+'/'+tag
            block=[r for i,r in enumerate(rows[key]) if (i in train)==(tag=='seen')]
            lists={frozenset(r['ids']) for r in block}
            bound=0
            for query in lists:
                a=np.array([r['want'] for r in block if frozenset(r['ids'])==query])
                bound+=int(np.maximum(a.sum(0),(1-a).sum(0)).sum())
            def right(m):
                return sum(x==y for r in block for x,y in zip(r['want'],r['choices'][m]))
            rates={}
            for m in modes:
                errors=[sum(u!=v for u,v in zip(r['gold'],r['guesses'][m])) for r in block]
                rates[m]=dict(whole=errors.count(0),bits=len(block)*6-sum(errors),right=right(m))
            sub=[v for v in block if v['replay']]
            mismatch=sum(r['replay']!=dict(answer=r['answers'],guess=r['guesses']['full']) for r in sub)
            groups[k]=dict(n=len(block),rates=rates,lists=len(lists),bound=bound,exact=right('exact'),
                           replay=len(sub),mismatch=mismatch)
            checks[k+'/archive']=right('exact')==len(block)*16 and mismatch==0
            if tag=='seen':
                checks[k+'/known']=right('full')>=576
            else:
                checks[k+'/bits']=rates['full']['bits']>=130
                checks[k+'/whole']=rates['full']['whole']>=18
                checks[k+'/long']=right('full')>=346
                checks[k+'/advantage']=right('full')>max(right(m) for m in modes[1:])
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Checked data partitions, forward passes, selections and held-out scores.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
