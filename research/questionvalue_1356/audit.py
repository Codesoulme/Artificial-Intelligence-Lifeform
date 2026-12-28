"""Rebuild lesson panels and score every answer by exhaustive deterministic traces."""
from pathlib import Path
import sys
import numpy as np
from collections import Counter
from train import ROOT,read
from pathjoins_1355.audit import world,combine,prune
METHODS=('learn','blind','random','rare','exclude','balance')


def design(u,training,size,train):
    rng=np.random.default_rng(u if training else u+size*100)
    if training:
        people=train*32
    elif size==3:
        people=sorted(set(range(64))-set(train))*4
    else:
        people=rng.choice(1024,96,replace=False).tolist()
    for p in people:
        k=int(rng.integers(1,6)) if training else 1
        r=1 if training else 3 if size==3 else 6
        sample=rng.choice(2*(size**2+size**3),k+8*r,replace=False).tolist()
        panels=[sample[i:i+8] for i in range(k,len(sample),8)]
        tests=[(int(rng.integers(2)),rng.integers(size,size=n).tolist()) for n in list(range(4,12))*4]
        yield p,sample[:k],panels,tests


def allowed(hist,bank,paths,masks):
    groups=prune([list(paths[q,y]) for q,y in hist])
    merged=list(map(combine,groups))
    options=[[i for i,m in enumerate(pair) if all(c&m for c in merged)] for pair in masks]
    return options


def vector(query,hist,options,bank):
    a,w=bank[query]
    old=[bank[i] for i,_ in hist]
    n=len(old)
    counts=Counter(j for _,seq in old for j in seq)
    freq=round(sum(counts[j] for j in w)*6/len(w))
    f=[int(len(w)==3),int(w[0]==w[-1]),int(w[0]==w[1]),int(w[-1]==w[-2]),n/6,
       sum(s==a and seq[0]==w[0] for s,seq in old)/n,
       sum(seq[-1]==w[-1] for s,seq in old)/n]
    sequence=[w[0],w[1] if len(w)>2 else None,w[-1]]
    f+=[counts[j]/n for j in sequence]
    compact=[(i,v) for i,v in enumerate(options) if len(v)==1]
    free={j for j,x in enumerate(options) if len(x)>1}
    def possible(state,i,picked):
        if i==len(w):
            return {state}
        key=2*w[i]+state
        values=[picked[key]] if key in picked else options[key]
        return set().union(*(possible(v,i+1,dict(list(picked.items())+[(key,v)])) for v in values))
    uncertain=len(possible(a,0,{}))==2
    f+=[int(uncertain),len(compact)/len(options)]
    for j in sequence:
        for s in (a,1-a):
            if j is None or 2*j+s in free:
                f.append(0)
            else:
                f.append(1 if options[2*j+s][0]==a else -1)
    return f,freq,uncertain


def forward(weights,inputs,blind):
    w,b,h,c=map(np.array,weights)
    assert [v.shape for v in (w,b,h,c)]==[(18,32),(32,),(32,),(1,)]
    x=np.array(inputs,float)
    if blind:
        x[:,10:]=0
    z=np.einsum('ij,jk->ik',x,w)+b
    return 1/(1+np.exp(-((np.tanh(z)*h).sum(1)+c[0])))


def audit(root):
    train=[i for i in range(64) if len(set([i%4,i//4%4,i//16]))<3]
    assert read(root/'fit.json')==dict(seeds=[3761560,4761560],train=train,steps=600,episodes=1280)
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    checks={}
    groups={}
    for size in [3,5]:
        rules,bank,paths,masks,trace=world(size)
        full=(1<<len(rules))-1
        accept={k:combine(v) for k,v in paths.items()}
        def testsets(tests):
            return [sum(1<<i for i,w in enumerate(rules) if trace(w,q)[-1]) for q in tests]
        def decidable(condition,v):
            return not (condition&v) or condition&v==condition
        def truths(condition,ones):
            return [1 if condition&v==condition else None if condition&v else 0 for v in ones]
        def labels(person,ids):
            return [(i,int(bool(accept[i,1]&(1<<person)))) for i in ids]
        def restrict(hist):
            result=full
            for q,y in hist:
                result&=accept[q,y]
            return result
        for seed,u in zip(('282000','283000'),(3761560,4761560)):
            data=read(root/(seed+'.json.gz'))
            if size==3:
                x=[]
                y=[]
                gains=[]
                for p,ids,menus,tests in design(u,True,size,train):
                    hist=labels(p,ids)
                    previous=restrict(hist)
                    ones=testsets(tests)
                    uncertain=[v for v in ones if not decidable(previous,v)]
                    opts=allowed(hist,bank,paths,masks)
                    gains.append([])
                    for q,r in labels(p,menus[0]):
                        x.append(vector(q,hist,opts,bank)[0])
                        updated=previous&accept[q,r]
                        gains[-1].append(sum(decidable(updated,v) for v in uncertain))
                    low,high=min(gains[-1]),max(gains[-1])
                    y.extend([(z-low)/(high-low) if high!=low else .5 for z in gains[-1]])
                assert data['gains']==gains
                for m in ('learn','blind'):
                    f=forward(data['nets'][m],x,m=='blind')
                    assert abs(np.mean((f-y)**2)-data['mse'][m])<1e-10
            k=seed+'/'+str(size)
            blocks=rows[k]
            assert len(blocks)==96
            stats={m:dict(full=Counter(),local=Counter(),final=0,empty=0,unique=0,
                        curve=[0]*(4 if size==3 else 7),wins=0,losses=0) for m in METHODS}
            for (p,ids,panels,tests),rec,block in zip(design(u,False,size,train),data['records'][str(size)],blocks,strict=True):
                ones=testsets(tests)
                assert set(rec)==set(block)==set(METHODS)
                for m in METHODS:
                    h=labels(p,ids)
                    rem=restrict(h)
                    known=[sum(decidable(rem,v) for v in ones)]
                    counts=[rem.bit_count()]
                    record=rec[m]
                    for panel,r in zip(panels,record['report'],strict=True):
                        opts=allowed(h,bank,paths,masks)
                        feats,rare,unc=zip(*(vector(i,h,opts,bank) for i in panel))
                        scores=[]
                        if m in ('learn','blind'):
                            scores=np.rint(forward(data['nets'][m],feats,m=='blind')*1e7).astype(int).tolist()
                            j=scores.index(max(scores))
                        elif m=='balance':
                            scores=[min((rem&accept[i,z]).bit_count() for z in (0,1)) for i in panel]
                            j=scores.index(max(scores))
                        elif m=='random':
                            j=0
                        else:
                            j=min(range(8),key=lambda i:(int(m=='exclude' and not unc[i]),rare[i],i))
                        assert r==dict(chosen=j,scores=scores)
                        h+=labels(p,[panel[j]])
                        rem&=accept[h[-1]]
                        counts.append(rem.bit_count())
                        known.append(sum(decidable(rem,v) for v in ones))
                    local=full
                    for i,options in enumerate(allowed(h,bank,paths,masks)):
                        local&=combine(masks[i][b] for b in options)
                    assert local&rem==rem and rem&(1<<p)
                    assert record['ids']==[q for q,_ in h] and record['ys']==[v for _,v in h]
                    check=dict(counts=counts,known=known)
                    s=stats[m]
                    for name,condition in [('full',rem),('local',local)]:
                        values=truths(condition,ones)
                        assert values==record[name]
                        right=32-values.count(None)
                        check[name]=dict(correct=right,wrong=0,unsafe=0,miss=known[-1]-right)
                        s[name].update(check[name])
                    assert block[m]==check
                    s['empty']+=sum(a==b for a,b in zip(counts,counts[1:]))
                    s['final']+=counts[-1]
                    s['unique']+=int(counts[-1]==1)
                    s['curve']=[a+b for a,b in zip(s['curve'],known)]
                    diff=block['learn']['known'][-1]-known[-1]
                    s['wins']+=int(diff>0)
                    s['losses']+=int(diff<0)
            groups[k]=stats
            checks[k+'/safety']=True
            val=stats['learn']['curve'][-1]
            for m in METHODS[1:5]:
                checks[k+'/'+m]=val>stats[m]['curve'][-1]
            checks[k+'/balance']=val*10>=stats['balance']['curve'][-1]*9
    assert set(rows)==set(groups)
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Rebuilt teaching gains, network outputs, choices and both answer paths.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
