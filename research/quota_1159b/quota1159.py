"""Separate the effect of allocation constraints from the learned value of a refresh."""
import numpy as np
from timing1158 import (N,T,R,LAG,DRAW,GROUPS,paired,feed,scheduler,fit_policy,session,
                         interval,success,metrics as fixed_metrics)
from lag1145 import counts

ARMS=('learned','active','age','shuffle','reset','win_learned','win_active','win_age')
BUDGET=T//4


def values(samples,horizon,quota):
    # E[max(skip, take + x)] via a sorted empirical distribution.
    x=np.sort(np.ravel(samples));m=len(x);prefix=np.r_[0.,np.cumsum(x)]
    v=np.zeros((horizon+1,quota+1));threshold=np.zeros_like(v)
    for n in range(1,horizon+1):
        if n<=quota:v[n,n]=n*prefix[-1]/m
        b=np.arange(1,min(n,quota+1));take=v[n-1,b-1];skip=v[n-1,b]
        threshold[n,b]=skip-take
        idx=np.searchsorted(x,threshold[n,b],side='right')
        v[n,b]=(idx*skip+(m-idx)*take+prefix[-1]-prefix[idx])/m
    return v,threshold


def tiny():
    from functools import lru_cache
    sample=[-.1,0.,0.,.3,.5];v,h=values(sample,7,4)
    @lru_cache(None)
    def solve(n,b):
        if b==0:return 0.
        if b==n:return np.mean(sample)*n
        return np.mean([max(solve(n-1,b),x+solve(n-1,b-1)) for x in sample])
    for n in range(8):
        for b in range(min(n,4)+1):assert abs(v[n,b]-solve(n,b))<1.e-12


def prepare(i,g,w,params,bank,tick):
    rng=np.random.default_rng(115800+i);logs=[];calls=0
    for j in range(4):
        d,e,init,*_=list(paired(30+i,j))[1]
        select=scheduler('pilot',slots=rng.integers(4,size=(T//4,N)))
        _,_,num,log=session(w,init,feed(d,e,g,'age',DRAW),params,tick,select,True)
        logs.append(log);calls+=num
    x,_,age,*_=[np.concatenate(c) for c in zip(*logs)]
    tables={}
    for a in ('learned','shuffle'):
        assert fit_policy(logs,115810+i,a=='shuffle')==bank[a]
        reward=(x@np.asarray(bank[a]['gain']))*age
        _,h=values(reward,T,BUDGET);tables[a]=h.tolist()
    return tables,dict(calls=calls,examples=int(age.size))


def allocate(arm,bank,tables):
    if arm.startswith('win_'):
        a=arm[4:];return scheduler(a,bank.get(a))
    a='learned' if arm=='reset' else arm
    left=np.full(N,BUDGET,int)
    if a in tables:h=np.asarray(tables[a]);gain=np.asarray(bank[a]['gain'])
    def select(t,x,age,used):
        n=T-t;assert ((left>=0)&(left<=n)).all()
        if a in tables:take=(age*(x@gain)>h[n,left])&(left>0)
        elif a=='active':take=age&(x[:,1]>0)
        elif a=='age':take=age
        else:raise ValueError(a)
        use=(left>0)&(take|(left==n));left[:]-=use
        if n==1:assert not left.any()
        return use
    return select


def metrics(d,e,init,g,tr,h,n,first,second):
    t=np.arange(T)[:,None];correct=tr[t,R,3+d['keys']]==e['current'];act=tr[:,:,13]>0
    assert (act.sum(0)==BUDGET).all()
    y=tr[:,:,21];avail=d['sparse'][:-LAG] if g=='sparse' else True
    assert (y[:LAG]==-1).all() and np.array_equal(y[LAG:],np.where(avail,tr[:-LAG,:,20]==e['current'][:-LAG],-1))
    q,acc=counts({**d,'full':g=='full'},e,init,'age',tr)
    near=np.zeros((T,N),bool);affected=e['age']&(e['past']!=e['current'])
    for key,at in [('out',first),('back',second)]:
        mask=(t>=at)&(t<at+16);near|=mask;q[key]=int(correct[mask].sum())
    assert (near.sum(0)==32).all()
    last=np.where(act,t,-1).max(0);gap=t-np.maximum.accumulate(np.where(act,t,-1),axis=0)
    q.update(visible=int((y>=0).sum()),refresh=int(act.sum()),calls=n,early=int(correct[1:17].sum()),
             correct=int(correct.sum()),near=int((correct&near).sum()),useful=int((affected&act).sum()),
             near_useful=int((near&affected&act).sum()),old_refresh=int((e['age']&act).sum()),
             near_wrong=int((near&~d['valid']&(tr[:,:,2]!=d['claim'])&(tr[t,R,3+d['keys']]==d['claim'])).sum()),
             spent_before_72=int((last<72).sum()),end_gap=int((T-1-last).sum()),longest=int(gap.max()),
             outside=int((act.reshape(-1,4,N).sum(1)!=1).sum()))
    return q,np.stack([correct[1:17].mean(0),correct.mean(0),acc,(correct&near).sum(0)/32])


def evaluate(i,w,personal,policies,tick=lambda:None,check=False):
    groups={};weights={}
    if check:tiny()
    for g in GROUPS:
        params=tuple(np.asarray(personal[g][k]) for k in ('deltas','rates'));bank=policies[g]
        tables,meta=prepare(i,g,w,params,bank,tick);weights[g]=tables
        cases={'steady':[],'switch':[]};per={c:{a:[] for a in ARMS} for c in cases}
        for j in range(4):
            previous={}
            for cond,(d,e,init,first,second,_) in zip(cases,paired(50+i,j)):
                scores={};t=np.arange(T)[:,None]
                for a in ARMS:
                    model=params if a!='reset' else (np.zeros_like(params[0]),params[1])
                    def run(replay=None):
                        return session(w,init,feed(d,e,g,'age',DRAW,replay),model,tick,allocate(a,bank,tables))
                    tr,h,n,_=run()
                    if cond=='steady':previous[a]=tr
                    else:assert np.array_equal(previous[a][t<first],tr[t<first])
                    if check and a in ('learned','active','age','reset'):
                        rt,rh,num,_=run(tr);assert np.array_equal(rt,tr) and np.array_equal(rh,h) and n==num
                    q,value=metrics(d,e,init,g,tr,h,n,first,second)
                    if a.startswith('win_'):
                        assert q['outside']==0
                        if check:
                            ref,v=fixed_metrics(d,e,init,g,tr,h,n,first,second)
                            assert all(q[k]==ref[k] for k in q.keys()&ref.keys()) and np.array_equal(v,value)
                    scores[a]=q;per[cond][a].append(value)
                cases[cond].append(scores)
        diff={}
        for c,p in per.items():
            means={a:np.mean(x,axis=0) for a,x in p.items()}
            diff[c]={a:[interval(v) for v in means['learned']-means[a]] for a in ARMS}
        def total(c,a,k):return sum(q[a][k] for q in cases[c])
        gain=all(diff['switch'][a][j][0]>0 for a in ('active','age','shuffle') for j in (1,3))
        safe=all(total('switch','learned',k)<=total('switch','active',k) for k in ('wrong','damage_time'))
        stable=total('steady','learned','correct')>=total('steady','active','correct')
        groups[g]=dict(training=meta,cases=cases,diff=diff,gain=gain,robust=safe,stable=stable,
                       absolute=[success(q['learned']) for c in cases.values() for q in c],passed=gain and safe and stable)
    return dict(groups=groups,passed=all(v['passed'] for v in groups.values())),weights
