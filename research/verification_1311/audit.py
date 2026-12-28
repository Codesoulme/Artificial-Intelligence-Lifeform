"""Recompute the two future-branch counts directly for every separating question."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read,prior
from retraction_1308.audit import tables

SCENARIOS=dict(none=[],first=[1],last=[12],early=[1,2],middle=[6,7],late=[11,12],spaced=[1,9],three=[2,5,8])


def choose(bank,counts,limit,r,plain,cache):
    key=(tuple(np.minimum(counts,limit+1)),r,limit,plain)
    if key in cache:
        return cache[key]
    a=np.zeros(bank.shape[1],dtype=int)
    yes=a.copy()
    no=a.copy()
    n=0
    for e in range(limit+1):
        group=bank[counts==limit-e]
        if not len(group):
            continue
        v=group.sum(axis=0)
        other=len(group)-v
        n+=len(group)
        a+=v
        future=r-1
        ways=[1,1+future,1+future+future*(future-1)//2]
        correct=ways[e]
        wrong=ways[e-1] if e else 0
        yes+=v*correct+other*wrong
        no+=other*correct+v*wrong
    valid=np.flatnonzero((a>0)&(a<n))
    choice=None
    if len(valid):
        if not plain:
            product=yes[valid]*no[valid]
            valid=valid[product==product.max()]
        quality=a[valid]*(n-a[valid])
        choice=int(valid[quality.argmax()])
    cache[key]=choice
    return choice


def verify(bank,test,true,flips,cache,method,rec,base):
    limit=1 if method in ('plain','weighted') else 2
    frozen=method in ('hold','reopen','extra','reserve')
    prefix=base[:10] if method=='reserve' else base if frozen else []
    budget=0 if method in ('hold','reopen') else 2 if frozen else 16 if method=='long' else 12
    errors=np.zeros(len(bank),int)
    log=[]
    drop=cost=seen=0
    for i in range(len(prefix)+budget):
        cap=1 if i<len(prefix) else limit
        if i<len(prefix):
            q=prefix[i][0]
        else:
            q=choose(bank,errors,limit,len(prefix)+budget-i,method=='plain',cache)
            if q is None:
                break
        cost+=1 if q<91 else 2
        seen+=int(i+1 in flips)
        y=int(bank[true,q])^int(i+1 in flips)
        errors+=(bank[:,q]!=y)
        live=np.where(errors<=cap)[0].tolist()
        log.append([q,y,live])
        if true not in live and not drop:
            drop=i+1
    assert log==rec['log']
    chosen=np.flatnonzero(errors<=limit)
    if limit==2:
        assert rec['final']==chosen.tolist()
    votes=test[chosen]
    preds=np.full(364,-4)
    if len(votes):
        accept=(votes.min(0)==votes.max(0))&(votes[0]>=0)
        preds[accept]=votes[0,accept]
    if method=='hold':
        if not any(errors<=1):
            preds.fill(-4)
    assert rec['now']==preds.tolist()
    gold=test[true]
    right=int((preds==gold).sum())
    skip=int((preds<0).sum())
    return dict(correct=right,wrong=364-right-skip,skip=skip,valid=int((gold>=0).sum()),
                cost=cost,asks=len(log),used=seen,lost=int(drop>0),firstDrop=drop,
                finalLost=int(errors[true]>limit),unique=int(len(chosen)==1),
                empty=int(len(chosen)==0),remaining=len(chosen))


def audit(root):
    fit=read(root/'fit.json')
    assert fit==prior('fit.json')[16:] and len(fit)==16
    rows=read(root/'decisions.json.gz')
    stats=read(root/'score.json')
    assert len(rows)==512
    methods=('plain','weighted','hold','reopen','reserve','extra','two','long')
    groups={}
    checks={}
    for seed in ['282000','283000']:
        data=read(root/(seed+'.json.gz'))
        hist=prior(seed+'.json.gz')['rows']
        assert len(data)==256
        agg={}
        splits={}
        for j,t in enumerate(fit):
            masks,table,swap=tables(t)
            bank=np.unpackbits(np.frombuffer(b''.join(x.to_bytes(12,'little') for x in masks),dtype=np.uint8)
                    .reshape(-1,12),axis=1,bitorder='little')[:,:92].T.copy().astype(np.int8)
            test=np.array(table)
            cache={}
            for k,idx in [('clean',0),('swap',swap)]:
                for f,flips in SCENARIOS.items():
                    name=f'{j}/{k}/{f}'
                    g=f'{seed}/{k}/{f}'
                    sessions=data[name]
                    assert set(sessions)==set(methods)
                    if f in ('none','first','last','early'):
                        old={'none':0,'first':1,'last':12,'early':13}[f]
                        assert all(hist[f'{j+16}/{k}/{old}'][m]==sessions[m] for m in methods[:2])
                    obs={}
                    for m in methods:
                        v=verify(bank,test,idx,flips,cache,m,sessions[m],sessions['weighted']['log'])
                        obs[m]=v
                        agg.setdefault(g,{}).setdefault(m,Counter()).update(v)
                    p,w=[np.asarray(sessions[m]['now']) for m in methods[:2]]
                    gold=test[idx]
                    both=(p>=0)&(w>=0)
                    a=int(((p!=gold)&both).sum())
                    b=int(((w!=gold)&both).sum())
                    split=[obs['plain']['wrong']-a,a,obs['weighted']['wrong']-b,b]
                    assert rows[seed+'/'+name]==dict(split=split,measures=obs)
                    splits.setdefault(g,np.zeros(4,dtype=int))[:]+=split
        for g,measures in agg.items():
            for v in measures.values():
                del v['firstDrop'],v['remaining']
            groups[g]=dict(totals={k:dict(v) for k,v in measures.items()},split=splits[g].tolist())
            if not g.endswith('/three'):
                z=measures['two']
                checks[g+'/coverage']=100*z['correct']>=90*z['valid']
                checks[g+'/safe']=z['wrong']==z['lost']==z['finalLost']==0
                checks[g+'/controls']=sum(measures[m]['wrong'] for m in ('hold','reopen','extra','reserve','long'))==0
    assert stats==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified branch totals, actual votes, delayed verification and paired error partition.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
