"""Direct sum of message vectors, alignment recovery and per-action verification."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read,fit_model,MODELS,matrix,examples


def direct(q,p,codes,params):
    active=np.array([[(v>>j)&1 for j in range(len(p))] for v in codes])
    query=np.array([[(v>>j)&1 for j in range(len(p))] for v in q])
    out={}
    for method in MODELS:
        a,b,c=params[method]
        embedding=np.zeros((len(q),len(codes),16))
        for i,j in enumerate(p if method=='edge' else range(len(p))):
            bit=active[:,j]
            incoming=a[query[:,i]] if method=='edge' else a[query[:,[r for r,v in enumerate(p) if v==j]]].sum(1)
            embedding+=np.tanh(incoming[:,None,:]+a[bit+2])
            if method=='relative':
                embedding-=np.tanh(a[bit]+a[bit+2])
        hidden=np.tanh(embedding@b[:-1]+b[-1])
        out[method]=1/(1+np.exp(-(hidden@c[:-1]+c[-1])))
    return out


def verify(q,p,codes,models,gaps):
    result=direct(q,p,codes,models)
    w=len(p)
    def mirror(x):
        return sum(2**(w-1-i) for i in range(w) if x&(1<<i))
    rev=direct([mirror(x) for x in q],[w-1-v for v in reversed(p)],[mirror(x) for x in codes],models)
    more=direct([x|2**w for x in q],p+[w],[x|2**w for x in codes],models)
    for m,z in result.items():
        assert np.allclose(gaps[m],[abs(z-rev[m]).max(),abs(z-more[m]).max()],atol=1e-10,rtol=0)
    z=matrix(q,p,codes)['degree']
    a,b=models['degree']
    u=np.column_stack([z.reshape(-1,6),np.ones(len(q)*len(codes))])
    pred=1/(1+np.exp(-(b[:-1]@np.tanh(a.T@u.T)+b[-1])))
    result['degree']=pred.reshape(len(q),len(codes))
    result['table']=np.asarray([[models['table'].get(tuple(v),0.) for v in row] for row in z])
    return result


def compatible(p):
    counts=Counter(p)
    if len(counts)==len(p):
        return [p]
    if len(counts)!=len(p)-1:
        return []
    drop=next(x for x in range(len(p)) if x not in counts)
    return [p[:i]+[drop]+p[i+1:] for i,v in enumerate(p) if counts[v]==2]


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    assert set(fit)=={'4','6','8','10','12'} and len(rows)==2112
    groups={}
    checks={}
    for m in MODELS:
        freq,z,y,wgt=examples(m)
        assert abs(wgt.sum()-1)<1e-12 and abs(wgt@y-1/16)<1e-12
    for seed in ('282000','283000'):
        models,trace=fit_model(int(seed))
        data=read(root/(seed+'.json.gz'))
        assert data['trace']==trace and len(data['rows'])==528
        for width,tasks in fit.items():
            w=int(width)
            assert len(tasks)==(16 if w>=10 else 48)
            for f in range(3):
                gaps=[]
                agg={tag:{m:[] for m in (*models,'enum')} for tag in ('mem','mixed')}
                for j,t in enumerate(tasks):
                    true=t['p']
                    p=t['maps'][f]
                    q=t['order'][0]
                    assert sorted(true)==list(range(w)) and sum(u!=v for u,v in zip(p,true))==f
                    codes=t['codes']
                    projected=[sum(1<<v for u,v in enumerate(true) if x&(1<<u)) for x in q]
                    assert len(set(q))==len(q)==len(codes)+(10 if w==10 else 1)
                    assert set(projected)>=set(codes) and len(set(codes))==len(codes)
                    if w==10:
                        assert all(sum(v.bit_count()==k for v in codes)==8 for k in range(1,6))
                    assert t['mixed'].count(-1)==t['mixed'].count(-2)==len(codes)//4
                    assert all(v==y or v in (-1,-2) for v,y in zip(t['mixed'],t['mem']))
                    record=data['rows'][f'{w}/{j}/{f}']
                    probs=verify(q,p,codes,models,record['gaps'])
                    gaps.append(record['gaps'])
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
                            event=dict(want=gold,ref=control,choices=choice)
                            if i==0:
                                event['gaps']=record['gaps']
                            assert rows[name][i]==event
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
                    group['maxGap']={m:np.max([v[m] for v in gaps],axis=0).tolist() for m in MODELS}
                    checks[key+'/order']=max(r[0] for r in group['maxGap'].values())<=1e-9
                    checks[key+'/extra']=group['maxGap']['relative'][1]<=1e-9
                    groups[key]=group
                    if f<2:
                        z=group['relative']
                        checks[key]=z['over']+z['wrong']==0 and 20*z['covered']>=19*group['enum']['correct']
                        if w==8 and tag=='mem' and f==1:
                            checks[key+'/gain']=z['correct']>442
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified counts, inference, all assignments and damaged-source outcomes.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
