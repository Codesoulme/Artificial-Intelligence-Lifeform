from fractions import Fraction as F
from time import perf_counter_ns
import numpy as np
from probe1131 import TRIPLES,T,N,GROUPS,LAG

ARMS=('adaptive','claim','fixed','no_repair','random','flat','perfect_claim')
PART=np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],
               [1,1,0,0],[1,0,1,0],[1,0,0,1]],bool)


def ceiling():
    # Expected MAP even with the preceding true state and immediate validity.
    scores=[]
    for old in range(4):
        p={}
        for truth in range(4):
            for message in range(4):
                prob=(F(3,4) if old==truth else F(1,12))*(F(1,2) if truth==message else F(1,6))
                p.setdefault((message,truth==message),[]).append(prob)
        assert sum(map(sum,p.values()))==1
        scores.append(sum(map(max,p.values())))
    assert scores==[F(8,9)]*4
    late=[scores[0]+(1-scores[0])*F(9,10)**t for t in range(72,96)]
    return dict(last=str(scores[0]),late=float(sum(late)/len(late)),start_exempt=True)


def norm(a):return a/a.sum(1,keepdims=True)


class Filter:
    def __init__(self,initial,n,arm,saved=None):
        self.arm=arm;self.rows=np.arange(n)
        self.belief=np.broadcast_to(.1+.6*np.eye(4)[initial],(n,10,4)).copy()
        self.hits=np.zeros((n,5));self.count=np.zeros((n,5))
        self.last=np.full((n,10),-1,'i2')
        self.buffer=np.full((LAG,n,11),-1,'i1')
        if saved is not None:
            for k,v in self.state().items():
                assert saved[k].shape==v.shape and saved[k].dtype==v.dtype
                setattr(self,k,saved[k].copy())

    def state(self):return {k:self.__dict__[k] for k in ('belief','hits','count','last','buffer')}

    def adjudicate(self,t,y):
        r=self.rows;changed=np.zeros(len(r),bool);stale=np.zeros_like(changed)
        if t<LAG:
            assert y is None
            return np.zeros_like(r),changed,stale
        old=self.buffer[t%LAG];key=old[:,0].copy();claim=old[:,1]
        sel=old[:,2:5];q=old[:,5:8];reply=old[:,8:11]
        # Only a validated claim reveals all three predicate targets.
        ok=(y==1)[:,None];correct=PART[q,claim[:,None]]==reply
        self.hits*=.94;self.count*=.94
        self.hits[r[:,None],sel]+=ok&correct
        self.count[r[:,None],sel]+=ok
        stale=(self.last[r,key]!=t-LAG)&(y>=0)
        if self.arm in ('no_repair','perfect_claim'):return key,changed,stale
        apply=(y>=0)&~stale
        p=self.belief[r,key].copy();was=p.argmax(1)
        p[r,claim]=0
        p=np.where((y==1)[:,None],np.eye(4)[claim],p)
        p=norm(np.maximum(p,1.e-14))
        self.belief[r[apply],key[apply]]=p[apply]
        changed=apply&(p.argmax(1)!=was)
        return key,changed,stale

    def advance(self,t,key,claim,feedback,explore,ask):
        r=self.rows;last,edited,stale=self.adjudicate(t,feedback)
        corrected=self.belief[r,last].argmax(1)
        prev=self.belief[r,key];prior=prev.argmax(1)
        p=prev*(2/3)+1/12
        p[r,claim]*=3
        if self.arm=='flat':p.fill(.25)
        p=norm(p)
        quality=(3+self.hits)/(4+self.count)
        sel=np.argsort(-quality,axis=1,kind='stable')[:,:3]
        if self.arm=='random' or not t%8:sel=TRIPLES[explore]
        parts=[];answers=[];used=np.zeros((len(r),7))
        for j in range(3):
            if self.arm in ('claim','perfect_claim'):q=claim
            elif self.arm=='fixed':q=np.full_like(key,4+j)
            else:q=(np.abs(p@PART.T-.5)+used).argmin(1)
            used[r,q]=1;parts.append(q)
            answer=ask(sel[:,j],q);answers.append(answer)
            w=quality[r,sel[:,j]].clip(.5,.995)
            if self.arm=='perfect_claim':w=np.ones_like(w)
            p=norm(p*np.where(PART[q]==answer[:,None],w[:,None],1-w[:,None]))
        tests=np.stack(parts,axis=1);bits=np.stack(answers,axis=1)
        self.buffer[t%LAG]=np.column_stack([key,claim,sel,tests,bits])
        self.last[r,key]=t;self.belief[r,key]=p
        return np.column_stack([last,edited,corrected,stale,prior,p.argmax(1),sel,tests,bits]).astype('i1')


def step(f,t,d,g):
    r=f.rows;key=d['keys'][t,r];claim=d['claim'][t,r];feedback=None
    if t>=LAG:
        u=t-LAG
        feedback=np.where(d['sparse'][u,r] if g=='sparse' else True,d['valid'][u,r],-1)
    truth=d['truth'][t,r,key]
    correct=d['shared' if g=='shared' else 'votes'][t,r]==d['valid'][t,r,None]
    if f.arm=='perfect_claim':correct=np.ones_like(correct)
    def ask(source,q):
        return PART[q,truth]==correct[r,source]
    return f.advance(t,key,claim,feedback,d['explore'][t,r],ask)


def simulate(d,initial,g,arm,tick):
    start=perf_counter_ns();f=Filter(initial,N,arm);rows=[]
    for t in range(T):
        if not t%12:tick()
        a=step(f,t,d,g);rows.append(np.column_stack([a,f.belief.argmax(2)]).astype('i1'))
    return np.stack(rows),perf_counter_ns()-start


def metrics(d,initial,trace):
    a=trace[:,:,:15];mem=trace[:,:,15:];keys=d['keys'];valid=d['valid'];claims=d['claim'];truth=d['truth']
    ix=np.arange(T)[:,None];r=np.arange(N);before=np.empty_like(mem);before[0]=initial;before[1:]=mem[:-1]
    assert np.all(np.diff(np.sort(a[:,:,6:9],axis=2),axis=2)>0)
    # Verify delayed repairs and current writes independently, including two writes to one key.
    last=a[:,:,0];edited=a[:,:,1].astype(bool);mid=before.copy()
    pre=mid[ix,r,last].copy();past=truth[np.maximum(ix-1,0),r,last]
    repair_bad=edited&(pre==past)&(a[:,:,2]!=past)
    repair_good=edited&(pre!=past)&(a[:,:,2]==past)
    mid[ix,r,last]=np.where(edited,a[:,:,2],pre)
    prior=mid[ix,r,keys];pred=a[:,:,5];now=truth[ix,r,keys]
    np.testing.assert_array_equal(prior,a[:,:,4]);mid[ix,r,keys]=pred
    np.testing.assert_array_equal(mid,mem)
    need=valid&(prior!=claims);miss=need&(pred!=claims);bad=~valid&(prior!=pred)&(pred==claims)
    wrong=(prior!=pred)&(pred!=now);damaged=(prior==now)&(pred!=now)
    acc=(mem==truth).mean(2)
    return dict(wrong=int(bad.sum()),negative=int((~valid).sum()),miss=int(miss.sum()),need=int(need.sum()),
        any_wrong=int(wrong.sum()),damaged=int(damaged.sum()),changes=int((pred!=prior).sum()),
        repair=int(edited.sum()),repair_good=int(repair_good.sum()),repair_bad=int(repair_bad.sum()),stale=int(a[:,:,3].sum()),
        mean=float(acc.mean()),late=float(acc[72:].mean()),shift=float(acc[48:60].mean()),
        initial=int((mem[0,:,0]==truth[0,:,0]).sum()),after_delay=int((mem[3,:,0]==truth[3,:,0]).sum())),acc[72:].mean(0)


def summarize(d,initial,traces,elapsed,ref):
    out={}
    for j,g in enumerate(GROUPS):
        results={};late={}
        for k,arm in enumerate(ARMS):
            results[arm],late[arm]=metrics(d,initial,traces[j,k]);results[arm]['ms']=float(elapsed[j,k]/1e6)
        late['previous']=(ref[j,0,72:,:,8:]==d['truth'][72:]).mean((0,2))
        results['previous']=dict(late=float(late['previous'].mean()))
        for arm in late:
            delta=late['adaptive']-late[arm];m=delta.mean();u=1.96*delta.std(ddof=1)/np.sqrt(N)
            results[arm]['diff']=[float(m-u),float(m),float(m+u)]
        q=results['adaptive'];passed=q['late']>.90 and results['claim']['diff'][0]>0 and q['wrong']<=.05*q['negative'] and q['miss']<=.10*q['need']
        out[g]=dict(passed=bool(passed),results=results)
    return out
