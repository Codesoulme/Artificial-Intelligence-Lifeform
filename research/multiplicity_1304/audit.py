"""Independent count reconstruction, batched forward evaluation and feasible-link check."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read,history,fit_model


def encode(q,p,codes):
    w=len(p)
    incidence=np.eye(w,dtype=int)[p]
    left=np.asarray([[(x>>i)&1 for i in range(w)] for x in q])
    right=np.asarray([[(x>>i)&1 for i in range(w)] for x in codes])
    freq=incidence.sum(0)
    counts=left@incidence
    local=np.stack([(freq-counts)@(1-right).T,(freq-counts)@right.T,
                    counts@(1-right).T,counts@right.T],axis=2)
    shape=local.shape[:2]
    def expand(a):
        return np.broadcast_to(a,shape)
    both=(counts*(freq==1))@right.T
    mis=expand(counts[:,freq==1].sum(1,keepdims=True))+expand(right[:,freq==1].sum(1))-2*both
    reps=counts[:,freq>1].sum(1,keepdims=True)
    degree=np.stack([mis,expand(freq[freq>1].sum()-reps),expand(reps),expand(right[:,freq>1].sum(1)),
                     expand(right[:,freq==0].sum(1)),expand(w-np.count_nonzero(freq))],axis=2)
    return dict(local=local,size=np.dstack([local,expand(right.sum(1))]),degree=degree)


def verify_training():
    labels={name:Counter() for name in ('local','size','degree')}
    pairs=[[0,1,2,3]]
    for i in range(4):
        for j in range(4):
            if i!=j:
                t=pairs[0].copy()
                t[i]=j
                pairs.append(t)
    for p in pairs:
        for m,z in encode(range(16),p,range(16)).items():
            for i in range(16):
                for j in range(16):
                    labels[m][tuple(z[i,j]),int(i==j)]+=1
    assert labels==history()
    h=labels['degree']
    return {v:h[v,1]/(h[v,0]+h[v,1]) for v,_ in h}


def compatible(p):
    counts=Counter(p)
    if len(counts)==len(p):
        return [p]
    if len(counts)!=len(p)-1:
        return []
    drop=next(x for x in range(len(p)) if x not in counts)
    return [p[:i]+[drop]+p[i+1:] for i,v in enumerate(p) if counts[v]==2]


def measure(inputs,models,tab):
    probs={}
    for name,z in inputs.items():
        a,b=models[name]
        flat=z.reshape(-1,z.shape[-1])
        mid=np.tanh(a.T@np.column_stack([flat,np.ones(len(flat))]).T)
        logit=b[:-1]@mid+b[-1]
        probs[name]=(1/(1+np.exp(-logit))).reshape(z.shape[:2])
    x=inputs['degree']
    raw=np.asarray([[tab.get(tuple(xij),-1) for xij in row] for row in x])
    probs['table']=np.where(raw<0,0,raw)
    return probs,int((raw<0).sum())


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    assert set(fit)=={'4','6','8','12'} and len(rows)==1920
    groups={}
    checks={}
    table=verify_training()
    for seed in ('282000','283000'):
        models,trace=fit_model(int(seed))
        data=read(root/(seed+'.json.gz'))
        assert data['trace']==trace and models['table']==table and len(data['rows'])==480
        for width,tasks in fit.items():
            w=int(width)
            assert len(tasks)==(16 if w==12 else 48)
            codes=[2**i+2**j for i,j in combinations(range(w),2)]
            for f in range(3):
                agg={tag:{m:[] for m in (*models,'enum')} for tag in ('mem','mixed')}
                for j,t in enumerate(tasks):
                    true=t['p']
                    p=t['maps'][f]
                    q=t['order'][0]
                    assert sorted(true)==list(range(w)) and sum(u!=v for u,v in zip(p,true))==f
                    assert len(q)==len(codes)+1 and set(q)>=set(codes)
                    assert t['mixed'].count(-1)==t['mixed'].count(-2)==len(codes)//4
                    assert all(v==y or v in (-1,-2) for v,y in zip(t['mixed'],t['mem']))
                    record=data['rows'][f'{w}/{j}/{f}']
                    probs,unseen=measure(encode(q,p,codes),models,table)
                    assert record['unknown']==unseen
                    poss=compatible(p)
                    for tag in agg:
                        tab=dict(zip(codes,t[tag]))
                        name=f'{seed}/{w}/{tag}/{f}/{j}'
                        assert len(rows[name])==len(q)
                        masses={}
                        for m,z in probs.items():
                            vals=np.asarray(t[tag])
                            totals=np.column_stack([z[:,vals==v].sum(1) for v in (0,1)])
                            assert np.allclose(totals,record['mass'][tag][m],atol=1e-9,rtol=0)
                            masses[m]=totals
                        for i,x in enumerate(q):
                            def read_label(link):
                                y=sum(2**v for v in range(w) if x&(1<<link.index(v)))
                                return tab.get(y,-3)
                            gold=read_label(true)
                            feasible=[read_label(z) for z in poss]
                            control=feasible[0] if feasible and min(feasible)>=0 and min(feasible)==max(feasible) else None
                            choice={}
                            for m,z in masses.items():
                                a,b=z[i]
                                choice[m]=0 if .9<=a<=1.1 and b<=.1 else 1 if .9<=b<=1.1 and a<=.1 else None
                            assert rows[name][i]==dict(want=gold,ref=control,choices=choice)
                            for m,v in dict(**choice,enum=control).items():
                                agg[tag][m].append((gold,v,control))
                for tag,variants in agg.items():
                    key=f'{seed}/{w}/{tag}/{f}'
                    group={}
                    for m,log in variants.items():
                        bad=[y for y,v,c in log if v is not None and y!=v]
                        correct=sum(y==v for y,v,c in log)
                        group[m]=dict(correct=correct,wrong=len(bad),defer=len(log)-correct-len(bad),
                            over=sum(c is None and v is not None for y,v,c in log),
                            covered=sum(c is not None and v==y for y,v,c in log),
                            new=bad.count(-3),missing=bad.count(-1),conflict=bad.count(-2),
                            oldWrong=sum(y>=0 for y in bad))
                    groups[key]=group
                    if f<2:
                        z=group['degree']
                        checks[key]=z['over']+z['wrong']==0 and 20*z['covered']>=19*group['enum']['correct']
                        if w==8 and tag=='mem' and f==1:
                            checks[key+'/gain']=z['correct']>442
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified counts, inference, all assignments and damaged-source outcomes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
