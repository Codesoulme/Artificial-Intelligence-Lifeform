"""Delayed evaluation of three-of-five source selection with individual memory."""
from itertools import combinations
from time import perf_counter_ns
import numpy as np

N,T=48,96
TRIPLES=np.array(list(combinations(range(5),3)))
GROUPS=('full','sparse','shared')
ARMS=('joint','independent','random_read','first_vote','random_vote','blind','no_write')
LAG=3


def generate(i,original):
    rng=np.random.default_rng(113100+i)
    # Source role is hidden. Each world gets a fresh permutation.
    role=rng.random((N,5)).argsort(1)
    k=rng.integers(10,size=(T,N));k[0]=0
    y=np.broadcast_to(original,(N,10)).copy();path=[]
    for t in range(T):
        if t:
            y[np.arange(N),k[t]]=(y[np.arange(N),k[t]]+rng.integers(1,4,N)*(rng.random(N)<.25))%4
        path.append(y.copy())
    truth=np.stack(path);actual=truth[np.arange(T)[:,None],np.arange(N),k]
    valid=rng.random((T,N))<.5;valid[0]=True
    claim=(actual+rng.integers(1,4,size=(T,N))*~valid)%4
    probs=np.array([[.86,.86,.94,.77,.57],[.62,.62,.51,.89,.96]])
    correct=rng.random((T,N,5))<probs[(np.arange(T)>=48).astype(int),None,:]
    copy=rng.random((T,N))<.90
    correct[:,:,1]=np.where(copy,correct[:,:,0],correct[:,:,1])
    correct=np.take_along_axis(correct,role[None],axis=2)
    votes=correct==valid[:,:,None]
    bad=rng.random((T,N))<.25
    sparse=rng.random((T,N))<.25
    explore=rng.integers(len(TRIPLES),size=(T,N))
    assert np.array_equal(valid,claim==actual)
    return dict(keys=k,truth=truth,valid=valid,claim=claim,role=role,explore=explore,
                votes=votes,shared=np.where(bad[:,:,None],~valid[:,:,None],votes),sparse=sparse)


class Probe:
    def __init__(self,n,arm,state=None):
        self.arm=arm;self.n=n
        self.hits=np.zeros((n,5));self.count=np.zeros_like(self.hits)
        self.together=np.zeros((n,5,5));self.failed=np.zeros_like(self.together)
        self.wait=np.full((LAG,n,5),-1,dtype=np.int8)
        if state is not None:
            for name,value in self.state().items():
                new=state[name]
                assert value.shape==new.shape and new.dtype==value.dtype
                setattr(self,name,new.copy())

    def state(self):
        return {k:v for k,v in vars(self).items() if isinstance(v,np.ndarray)}

    def update(self,t,feedback):
        past=self.wait[t%LAG]
        if t<LAG:
            assert feedback is None
            return
        if self.arm in ('blind','no_write','first_vote','random_vote'):return
        ok=(feedback[:,None]>=0)&(past>=0)
        fail=ok&(past!=feedback[:,None])
        self.hits=.94*self.hits+(ok&~fail)
        self.count=.94*self.count+ok
        self.failed=.94*self.failed+(fail[:,:,None]&fail[:,None,:])
        self.together=.94*self.together+(ok[:,:,None]&ok[:,None,:])

    def select(self,t,explore):
        p=(3+self.hits)/(5+self.count)
        raw=np.log(p/(1-p)).clip(0,4)
        err=1-p
        extra=self.failed-self.together*err[:,:,None]*err[:,None,:]
        scale=np.sqrt((p*err)[:,:,None]*(p*err)[:,None,:])
        corr=np.clip(extra/(1.5+self.together*scale),0,1)
        corr[:,np.arange(5),np.arange(5)]=0
        if self.arm=='independent':corr.fill(0)
        cand=TRIPLES
        adjustment=corr[:,cand[:,:,None],cand[:,None,:]].sum(3)
        weight=raw[:,cand]/(1+adjustment)
        best=weight.sum(2).argmax(1)
        if self.arm in ('first_vote','no_write'):best=np.zeros_like(best)
        elif self.arm in ('random_read','random_vote') or t%8==0:best=explore
        return cand[best],weight[np.arange(self.n),best]

    def decide(self,t,selected,weight,observations):
        assert observations.shape==(self.n,3)
        pending=self.wait[t%LAG]
        pending.fill(-1)
        np.put_along_axis(pending,selected,observations.astype('i1'),axis=1)
        if self.arm=='no_write':return np.zeros(self.n,dtype='i1')
        if self.arm in ('first_vote','random_vote'):
            return np.where(observations.sum(1)>=2,1,-1).astype('i1')
        score=((observations*2.-1)*weight).sum(1)
        return np.where(score>=np.log(4),1,np.where(score<=-np.log(4),-1,0)).astype('i1')


def step(probe,t,d,g,n,alter=False):
    feedback=None
    if t>=LAG:
        j=t-LAG
        visible=d['sparse'][j,:n] if g=='sparse' else np.ones(n,bool)
        feedback=np.where(visible,d['valid'][j,:n],-1)
    probe.update(t,feedback)
    chosen,w=probe.select(t,d['explore'][t,:n])
    ballots=d['shared' if g=='shared' else 'votes'][t,:n]
    if alter:
        mask=np.zeros_like(ballots)
        np.put_along_axis(mask,chosen,True,axis=1)
        ballots=np.where(mask,ballots,~ballots)
    obs=np.take_along_axis(ballots,chosen,axis=1)
    action=probe.decide(t,chosen,w,obs)
    return chosen,obs,action


def simulate(d,initial,g,arm,tick,alter=False):
    start=perf_counter_ns();probe=Probe(N,arm);mem=np.broadcast_to(initial,(N,10)).copy()
    output=[];r=np.arange(N)
    for t in range(T):
        if not t%12:tick()
        chosen,obs,act=step(probe,t,d,g,N,alter)
        key=d['keys'][t];claim=d['claim'][t];old=mem[r,key].copy()
        write=(act==1)&(claim!=old)
        mem[r[write],key[write]]=claim[write]
        output.append(np.column_stack((chosen,obs,act,old,mem)).astype('i1'))
    return np.stack(output),perf_counter_ns()-start


def metrics(d,trace):
    valid=d['valid'];claim=d['claim'];act=trace[:,:,6];prior=trace[:,:,7]
    mem=trace[:,:,8:];need=(prior!=claim)&valid;bad=(act==1)&~valid&(prior!=claim)
    missed=need&(act!=1);acc=(mem==d['truth']).mean(2)
    chosen=trace[:,:,:3];role=np.take_along_axis(d['role'][None],chosen,axis=2)
    assert (np.diff(chosen,axis=2)>0).all()
    def ratio(a,b):return float(a.sum()/b.sum())
    return dict(wrong=ratio(bad,~valid),wrong_n=int(bad.sum()),negative=int((~valid).sum()),
                miss=ratio(missed,need),miss_n=int(missed.sum()),need=int(need.sum()),
                pending=float((act==0).mean()),accepted_false=float((act[~valid]==1).mean()),
                mean=float(acc.mean()),half=float(acc[:48].mean()),shift=float(acc[48:60].mean()),
                late=float(acc[72:].mean()),final=float(acc[-1].mean()),
                first=int((mem[0,:,0]==d['truth'][0,:,0]).sum()),
                duplicates=float(((role<2).sum(2)==2).mean()),
                primary=float((role[:48]==2).any(2).mean()),best_late=float((role[72:]==4).any(2).mean()),
                checks=int(np.prod(act.shape)*3)),acc[72:].mean(0)


def summarize(d,traces,elapsed):
    out={}
    for j,g in enumerate(GROUPS):
        results={};late={}
        for k,arm in enumerate(ARMS):
            results[arm],late[arm]=metrics(d,traces[j,k]);results[arm]['ms']=float(elapsed[j,k]/1e6)
        for arm in ARMS[1:]:
            delta=late['joint']-late[arm];m=delta.mean();r=1.96*delta.std(ddof=1)/np.sqrt(len(delta))
            results[arm]['diff']=[float(m-r),float(m),float(m+r)]
        s=results['joint'];passed=bool(s['wrong']<=.05 and s['miss']<=.10 and s['late']>=.90 and results['random_vote']['diff'][0]>0)
        out[g]=dict(results=results,passed=passed)
    return out
