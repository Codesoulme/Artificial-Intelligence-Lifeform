import numpy as np
from extent1124 import projected,GROUPS
from route1116 import basis,write_rows,N
ARMS=('compact','fixed','ordered','archive')
CAP=3.5999998**2

def costs(w):return (w.astype(float)**2).sum(-1)

def rows(bank,ix,y):
    keys=ix.ravel();r=bank['r'];scale=.05/.002
    return write_rows(bank['x'][keys],bank['b'][keys]*scale,(basis(r).T@r)*scale,y.ravel()).reshape(N,24,3).astype('f')

def optimal(diff,mask,free):
    dp=np.full((len(diff),25),np.inf);dp[:,0]=0.
    for j in range(24):
        cost=np.where(mask[:,j],diff[:,j],np.inf)
        dp[:,1:]=np.minimum(dp[:,1:],dp[:,:-1]+cost[:,None])
    return ((dp<=free[:,None])*np.arange(25)).max(1)

def pack(old,new,mask,ordered=False):
    before=costs(old);diff=costs(new)-before;free=CAP-before.sum(1)
    assert free.min()>=0
    if ordered:
        chosen=mask&(diff<=0);left=free-(chosen*diff).sum(1)
        for j in range(24):
            add=mask[:,j]&~chosen[:,j]&(diff[:,j]<=left);left-=np.where(add,diff[:,j],0.);chosen[:,j]|=add
    else:
        order=np.where(mask,diff,np.inf).argsort(axis=1,kind='stable')
        inc=np.take_along_axis(np.where(mask,diff,0.),order,axis=1);chosen=np.zeros_like(mask)
        np.put_along_axis(chosen,order,np.cumsum(inc,axis=1)<=free[:,None],axis=1);chosen&=mask
        np.testing.assert_array_equal(chosen.sum(1),optimal(diff,mask,free))
    result=np.where(chosen[:,:,None],new,old)
    assert np.max(costs(result).sum(1))<=3.6**2
    return result,chosen

def allocate(bank,w,d,flags,targets,archive,tick):
    ix=d['ix'];people=np.arange(N)[:,None];old=projected(bank,ix,w);orig=w[people,ix];unseen=w.copy();unseen[people,ix]=0
    assert not np.any(unseen);keep=rows(bank,ix,old)
    keep=np.where((costs(keep)<costs(orig))[:,:,None],keep,orig)
    out=dict(before=old,original=costs(orig).sum(1),reduced=costs(keep).sum(1));schemes={k:[] for k in ARMS};weights=[]
    for j,step in enumerate(flags):
        tick();sel=step[:,0];target=targets[j];new=rows(bank,ix,target);ideal=(archive+d['delta'][:,None])%4;idealrows=rows(bank,ix,ideal)
        for k in ARMS:
            goal=ideal if k=='archive' else target;mask=sel&(goal!=old)
            v,chosen=pack(orig if k=='fixed' else keep,idealrows if k=='archive' else new,mask,k=='ordered')
            restored=np.zeros_like(w);restored[people,ix]=v
            pred=projected(bank,ix,restored);np.testing.assert_array_equal(pred,np.where(chosen,goal,old))
            if k=='compact':weights.append(restored)
            schemes[k].append(np.stack([pred,(mask&~chosen).astype(int)],axis=0))
    return dict(**out,**{k:np.stack(v) for k,v in schemes.items()},w=np.stack(weights))

def stats(sim,flags,d,o,z,prev,orig):
    out={};passed=True;people=np.arange(N)
    for j,name in enumerate(GROUPS):
        y=sim['truth'][j];changed=sim['scopes'][j];stable=(~changed)&(o['before']==sim['old']);sel=flags[j,:,0]
        score=z[j];pred=score.argmax(-1);flips=int((pred!=o['compact'][j,0]).sum());goal=prev['protectedgoal'][j]
        reject=o['compact'][j,1].astype(bool);bad=int(((pred!=goal)&sel&~reject).sum());invalid=int(((pred!=o['before'])&(~sel|reject)).sum())
        sort=np.sort(score,axis=-1);gaps=sort[:,:,-1]-sort[:,:,-2];base=np.sort(orig,axis=-1);prior=base[:,:,-1]-base[:,:,-2]
        def mean(x):return float(x.mean()) if x.size else None
        row=dict(total=int(changed.sum()),flips=flips,unmarked=bad,invalid=invalid,anchor_reject=int(reject[people,d['a']].sum()),min_gap=float(gaps.min()),kept_gap=mean(gaps[~sel]),old_gap=mean(prior[~sel]),rms=(float(np.sqrt(((score-orig)[~sel]**2).mean())) if (~sel).any() else None))
        for k in ARMS:
            v=o[k][j,0];row[k]=dict(correct=int(((v==y)&changed).sum()),forgot=int(((v!=y)&stable).sum()),refused=int(o[k][j,1].sum()))
        row['previous']=int(((prev['protectedpred'][j]==y)&changed).sum())
        if j<7:passed=passed and not (bad or invalid or flips or row['compact']['forgot']) and row['compact']['correct']>=.9*row['total']
        out[name]=row
    return dict(passed=bool(passed),results=out,norm=[np.quantile(np.sqrt(o[k]),[0,.5,1]).tolist() for k in ('original','reduced')])
