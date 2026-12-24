"""Shared local recurrent updater. Training receives only delayed binary labels."""
from time import perf_counter_ns
import numpy as np
from probe1131 import N,T,LAG,GROUPS,TRIPLES,generate
from measure1132 import PART

ARMS=('net','linear','initial','no_prior','no_repair','permuted')
EYE=np.eye(4)


def visible(d,g,t,rows):
    if t<LAG:return np.full(len(rows),-1,int)
    j=t-LAG
    mask=d['sparse'][j,rows] if g=='sparse' else True
    return np.where(mask,d['valid'][j,rows],-1)


class Channel:
    def __init__(self,n,saved=None):
        self.hits=np.zeros((n,5));self.count=np.zeros_like(self.hits)
        self.ring=np.zeros((LAG,n,8),dtype='i1')
        if saved is not None:
            for k,v in self.state().items():
                assert saved[k].shape==v.shape and saved[k].dtype==v.dtype
                setattr(self,k,saved[k].copy())

    def state(self):return vars(self).copy()

    def ask(self,t,key,claim,y,explore,read):
        r=np.arange(len(key));old=self.ring[t%LAG].copy()
        past=old[:,0];msg=old[:,1];sources=old[:,2:5];ans=old[:,5:]
        stale=(self.ring[np.arange(t-2,t)%LAG,:,0]==past).any(0)
        apply=np.where(stale,-1,y)
        if t>=LAG:
            correct=PART[4:7,msg].T==ans
            self.hits*=.94;self.count*=.94
            self.hits[r[:,None],sources]+=correct&(y==1)[:,None]
            self.count[r[:,None],sources]+=(y==1)[:,None]
        quality=(3+self.hits)/(4+self.count)
        selected=np.argsort(-quality,axis=1,kind='stable')[:,:3] if t%8 else TRIPLES[explore]
        obs=read(selected)
        self.ring[t%LAG]=np.column_stack([key,claim,selected,obs])
        support=2.*(obs[:,None,:]==PART[4:7].T[None,:,:])-1
        rel=quality[r[:,None],selected]-.5
        x=np.concatenate([np.ones((len(r),4,1)),EYE[claim,:,None],support,support*rel[:,None,:]],axis=2)
        return dict(x=x,key=key,claim=claim,past=past,msg=msg,apply=apply,y=y,sel=selected,bits=obs)


def packet(channel,d,g,t,n):
    r=np.arange(n);key=d['keys'][t,r];claim=d['claim'][t,r];y=visible(d,g,t,r)
    def sensor(sel):
        truth=d['truth'][t,r,key]
        good=d['shared' if g=='shared' else 'votes'][t,r[:,None],sel]==d['valid'][t,r,None]
        return PART[4:7,truth].T==good
    return channel.ask(t,key,claim,y,d['explore'][t,r],sensor)


def history(d,g):
    channel=Channel(N)
    rows=[packet(channel,d,g,t,N) for t in range(T)]
    # The only targets are the delayed returns received by the last step.
    for t,a in enumerate(rows):a['target']=rows[t+LAG]['y'] if t+LAG<T else np.full(N,-1)
    return rows


def softmax(z):
    a=np.exp(z-z.max(axis=-1,keepdims=True));return a/a.sum(axis=-1,keepdims=True)


def repair(old,claim,apply):
    yes=apply==1;no=apply==0
    mask=~yes[:,None]
    return np.where(mask,old-8*no[:,None]*EYE[claim],8*EYE[claim]),mask


def initialize(seed,linear=False):
    rng=np.random.default_rng(seed)
    return {'a':rng.normal(0,.22,(9,1 if linear else 12)),**({} if linear else {'b':rng.normal(0,.15,12)})}


def model(w,x,old,blank=False):
    p=softmax(old) if not blank else np.full_like(old,.25)
    u=np.concatenate([x,p[:,:,None]-.25],2).reshape(-1,9)
    h=u@w['a']
    if 'b' in w:
        h=np.tanh(h);v=h@w['b']
    else:v=h[:,0]
    z=5*np.tanh(v.reshape(len(old),4)/5)
    return z,(p,u,h)


def learn_loss(w,episodes,init,grad=True):
    n=len(init);r=np.arange(n);mem=3*EYE[init];tape=[];loss=0.;count=0
    for e in episodes:
        key=e['key'];msg=e['claim'];past=e['past'];y=e['target']
        mem[r,past],mask=repair(mem[r,past],e['msg'],e['apply'])
        z,cache=model(w,e['x'],mem[r,key]);mem[r,key]=z
        prob=softmax(z);p=prob[r,msg];take=y>=0
        loss-=np.log(np.where(y==1,p,1-p)[take]).sum();count+=int(take.sum())
        if grad:
            dz=(EYE[msg]-prob)*np.where(take,(p-y)/(1-p),0)[:,None]
            tape.append((cache,z,dz,key,past,mask))
    if not grad:return loss/count
    state=np.zeros_like(mem);dw={k:np.zeros_like(v) for k,v in w.items()}
    for (p,u,h),z,dz,key,past,mask in reversed(tape):
        dv=((dz+state[r,key])*(1-(z/5)**2)).ravel()
        if 'b' in w:
            dw['b']+=dv@h;dh=dv[:,None]*w['b']*(1-h*h)
        else:dh=dv[:,None]
        dw['a']+=u.T@dh
        dp=(dh@w['a'][-1]).reshape(n,4)
        state[r,key]=p*(dp-(dp*p).sum(1,keepdims=True))
        state[r,past]*=mask
    return loss/count,{k:v/count for k,v in dw.items()}


def fit(i,tick):
    rng=np.random.default_rng(113300+i);start=perf_counter_ns()
    orig=rng.integers(4,size=10);d=generate(200+i,orig);groups=[history(d,g) for g in GROUPS]
    init=np.tile(orig,(N,1));init[:,0]=(init[:,0]+rng.integers(1,4,N))%4
    bank={};details={};initial=initialize(113300+i);bank['initial']=initial
    for arm in ('net','linear','permuted'):
        tick();w=initialize(113300+i,arm=='linear');m={k:np.zeros_like(v) for k,v in w.items()};v={k:b.copy() for k,b in m.items()}
        groups2=groups
        if arm=='permuted':
            groups2=[]
            for group in groups:
                items=[]
                for e in group:
                    y=e['target'].copy();y[y>=0]=rng.permutation(y[y>=0]);items.append({**e,'target':y})
                groups2.append(items)
        # A batch includes equal numbers from each feedback regime.
        data=[{k:np.concatenate([g[t][k] for g in groups2]) for k in groups2[0][t]} for t in range(T)]
        states=np.tile(init,(len(GROUPS),1));eps=1e-5
        vec={k:rng.normal(size=b.shape) for k,b in w.items()}
        def f(s):return learn_loss({k:b+s*vec[k] for k,b in w.items()},data,states,False)
        loss,g=learn_loss(w,data,states);err=abs((f(eps)-f(-eps))/(2*eps)-sum((g[k]*vec[k]).sum() for k in g))
        assert err<1.e-6,err
        for j in range(1,81):
            tick();_,g=learn_loss(w,data,states)
            for k in w:
                m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2
                w[k]-=.035*(m[k]/(1-.9**j))/(np.sqrt(v[k]/(1-.999**j))+1.e-8)
        details[arm]=dict(initial=float(loss),final=float(f(0)),gradient=float(err),labels=int(sum((e['target']>=0).sum() for e in data)))
        bank[arm]=w
    details['ms']=(perf_counter_ns()-start)/1e6
    return bank,details


def quantize(z):
    return np.round(z,2)-np.arange(4)*.001


def simulate(history,init,bank,arm,rounded=False):
    mem=np.broadcast_to(3*EYE[init],(N,10,4)).copy();r=np.arange(N);trace=[]
    w=bank.get(arm,bank['net'])
    for e in history:
        key=e['key'];past=e['past'];before=mem[r,past].argmax(1)
        if arm!='no_repair':
            values,_=repair(mem[r,past],e['msg'],e['apply'])
            mem[r,past]=values
        mid=mem[r,past].argmax(1);prior=mem[r,key].argmax(1)
        z,_=model(w,e['x'],mem[r,key],arm=='no_prior')
        mem[r,key]=quantize(z) if rounded else z
        trace.append(np.column_stack([before,mid,prior,mem.argmax(2)]).astype('i1'))
    return np.stack(trace)


def stats(d,trace):
    valid=d['valid'];claim=d['claim'];k=d['keys'];r=np.arange(N);t=np.arange(T)[:,None]
    mem=trace[:,:,3:];pred=mem[t,r,k];prior=trace[:,:,2];actual=d['truth'][t,r,k]
    acc=(mem==d['truth']).mean(2);need=valid&(prior!=claim);change=prior!=pred
    return dict(late=float(acc[72:].mean()),mean=float(acc.mean()),wrong=int((~valid&change&(pred==claim)).sum()),
                negative=int((~valid).sum()),miss=int((need&(pred!=claim)).sum()),need=int(need.sum()),
                damaged=int(((prior==actual)&change).sum()),change=int(change.sum())),acc[72:].mean(0)
