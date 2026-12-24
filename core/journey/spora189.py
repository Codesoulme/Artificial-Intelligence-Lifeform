"""SPORA T research implementation. A causal segment is one observable event."""
import numpy as np
from tape189 import Tensor,stack,cross

V,D,K,H,R,L=512,128,64,4,16,4
SITES=(2,4);SPEC='spora-t/189.1';RATE=.15;MU=.35;DECAY=.002;CLIP=6.

def init(seed,dtype=np.float32):
    r=np.random.default_rng(seed);p={}
    def mat(k,i,j,scale=1.):p[k]=r.normal(0,scale/np.sqrt(i),(i,j)).astype(dtype)
    mat('tokens',V,D,2.0);mat('position',256,D,.45)
    for i in range(1,L+1):
        b=f'b{i}.';mat(b+'qkv',D,3*D,.85);mat(b+'mix',D,D,.45);mat(b+'up',D,4*D,.9);mat(b+'down',4*D,D,.45)
        for s in ('a','f'):p[b+s]=np.ones(D,dtype=dtype)
    for i in SITES:
        b=f'm{i}.';mat(b+'q',D,K);p[b+'key']=p[b+'q'].copy();mat(b+'values',V,K,2.8);mat(b+'out',K,D,1.5)
        mat(b+'gate',D+2,1,.4);mat(b+'router',D,2,.4);mat(b+'local',D,4,.3);mat(b+'decode',K,4)
        mat(b+'F1',K,K);mat(b+'F2',K,K,.4)
        for a in ('P0','P1'):mat(b+a+'a',K,R);mat(b+a+'b',R,K,.2)
    mat('source',D,2);p['final']=np.ones(D,dtype=dtype);return p

def count(p):
    sizes=dict(theta=0,slow=0,fast_initial=0)
    for k,v in p.items():sizes['slow' if '.P' in k else 'fast_initial' if '.F' in k else 'theta']+=int(v.size)
    return dict(**sizes,total=sum(sizes.values()))

def norm(x):return x*(x.square().mean(-1)+1e-5).rsqrt()
def direction(x):return x*(x.square().sum(-1)+1.e-6).rsqrt()
def gelu(x,derivative=False):
    a=.7978845608028654;b=.044715;t=((x+x.square()*x*b)*a).tanh();y=x*(1+t)*.5
    if derivative:return y,(1+t)*.5+x*(1-t.square())*(1+3*b*x.square())*(.5*a)
    return y

def limit(x):return Tensor(np.minimum(x.v,1),(x,),lambda g:x.addgrad(g*(x.v<1)))
def join_gate(x,entropy,source,w):
    return .5+.5*((x@w[:D]+entropy*w[D]+source*w[D+1])*.5).tanh()

def block(x,p,i):
    n,t,_=x.shape;b=f'b{i}.';u=(norm(x)*p[b+'a'])@p[b+'qkv']
    q,k,v=[u[:,:,j*D:(j+1)*D].reshape(n,t,H,D//H).swap(1,2) for j in range(3)]
    mask=np.triu(np.full((t,t),-1.e5,dtype=x.v.dtype),1);prob=((q@k.swap())*((D//H)**-.5)+mask).softmax()
    x=x+((prob@v).swap(1,2).reshape(n*t,D)@p[b+'mix']).reshape(n,t,D)
    return x+(gelu((norm(x)*p[b+'f'])@p[b+'up'])@p[b+'down'])

def start(params,n):
    state={}
    for i in SITES:
        b=f'm{i}.'
        for k in ('1','2'):
            a=params[b+'F'+k];state[b+'F'+k]=np.broadcast_to(a,(n,K,K)).copy();state[b+'U'+k]=np.zeros((n,K,K),dtype=a.dtype)
    return state

def write(x,y,f,u,initial,eligible,mode):
    # Exact graph of a clipped gradient step for ||GELU(k W1) W2 - v||^2.
    h,der=gelu(x@f[0],True);res=h@f[1]-y
    g=[x.swap()@((res@f[1].swap())*der*2),h.swap()@res*2]
    length=g[0].square().sum((1,2))+g[1].square().sum((1,2));clip=limit((length+1e-12).rsqrt()*CLIP)
    magnitude=res.square().sum(2);gate=.5+.5*(magnitude*.5).tanh()
    if mode=='first':g=[Tensor(t.v) for t in g];clip=Tensor(clip.v);gate=Tensor(gate.v)
    momentum=[old*MU+grad*clip for old,grad in zip(u,g)]
    new=[a-(gate*m+(a-o)*DECAY)*RATE*eligible for a,m,o in zip(f,momentum,initial)]
    return new,[m*eligible+old*(1-eligible) for m,old in zip(momentum,u)]

def final_positions(x,positions):
    n=len(positions);r=np.arange(n);value=x.v[r,positions]
    def back(g):
        if x.g is None:x.g=np.zeros_like(x.v)
        x.g[r,positions]+=g
    return Tensor(value,(x,),back)

def memory(x,p,i,n,s,end,source,answers,writable,state,mode,constant,tick):
    t=x.shape[1];b=f'm{i}.';v=norm(x);q=direction(v@p[b+'q'])*1.6;last=final_positions(v,end);keys=(direction(last@p[b+'key'])*1.6).reshape(n,s,K)
    choice=(v@p[b+'router']).softmax();slow=[]
    for j in range(2):
        a=b+'P'+str(j);slow.append((gelu(q@p[a+'a'])@p[a+'b'])*choice[:,:,j:j+1])
    local=(v@p[b+'local']).softmax();entropy=-(local*(local+1.e-9).log()).sum(-1)*.72134752
    gate=join_gate(v,entropy,source.reshape(n*s,1,1),p[b+'gate'])
    initial=[p[b+'F'+k] for k in ('1','2')];zero=np.zeros((n,K,K),dtype=x.v.dtype)
    if state is None:f=[m+zero for m in initial];u=[Tensor(zero),Tensor(zero)]
    else:f=[Tensor(state[b+'F'+k]) for k in ('1','2')];u=[Tensor(state[b+'U'+k]) for k in ('1','2')]
    query=q.reshape(n,s,t,K);reads=[];basis=direction(p[b+'values'][answers]);detached=basis.v if constant is None else constant[b]
    for j in range(s):
        if j%4==0:tick()
        reads.append(gelu(query[:,j]@f[0])@f[1]);allow=writable[:,j,None,None]
        if mode!='off' and allow.any():f,u=write(keys[:,j:j+1],detached[:,j:j+1],f,u,initial,allow,mode)
    updated={b+name+str(k+1):item.v.copy() for name,group in [('F',f),('U',u)] for k,item in enumerate(group)}
    fast=stack(reads).reshape(n*s,t,K);readout=fast+slow[0]+slow[1]
    y=x+gate*(readout@p[b+'out']);return y,updated,basis,keys,gate

def forward(params,batch,*,state=None,mode='exact',grad=False,constant=None,tick=lambda:None):
    tokens,source,answers,writable,nwrite,options=batch;n,s,t=tokens.shape;dtype=params['tokens'].dtype
    assert mode in ('exact','off','first') and 0<=nwrite<=s and t<=256 and tokens.min()>=0 and tokens.max()<V
    assert all(z.shape==(n,s) for z in (source,answers,writable)) and np.isin(writable,[0,1]).all() and (writable<=source).all() and not writable[:,nwrite:].any()
    assert np.isin(source,[0,1]).all() and np.isin(answers,options).all() and len(options)==4 and len(set(options))==4
    end=(tokens!=0).sum(2).ravel()-1;assert (end>=0).all() and np.array_equal(tokens.reshape(-1,t)!=0,np.arange(t)<=end[:,None])
    p={k:Tensor(v,track=grad) for k,v in params.items()};x=p['tokens'][tokens.reshape(n*s,t)]+p['position'][:t];next_state={};aux=[];anchors={};stats={};all_keys={}
    for i in range(1,L+1):
        tick();x=block(x,p,i)
        if i not in SITES:continue
        x,after,val,keys,gate=memory(x,p,i,n,s,end,source.astype(dtype),answers,writable.astype(dtype),state,mode,constant,tick)
        next_state.update(after);b=f'm{i}.';anchors[b]=val.v.copy();all_keys[b]=keys.v.copy();stats[b]=[float(gate.v.mean()),float(np.std(val.v,axis=(0,1)).mean())]
        if nwrite:
            labels=(answers[:,:nwrite,None]==np.asarray(options)).argmax(2);aux.append(cross(val[:,:nwrite]@p[b+'decode'],labels))
    out=norm(x)*p['final'];last=final_positions(out,end).reshape(n,s,D);z=last@p['tokens'][np.asarray(options)].swap();src=last@p['source'];loss=None;details={}
    if nwrite and nwrite<s:
        target=(answers[:,nwrite:,None]==np.asarray(options)).argmax(2);task=cross(z[:,nwrite:],target);source_loss=cross(src[:,:nwrite],source[:,:nwrite].astype(int));loss=task+.1*source_loss+.15*sum(aux)
        details=dict(task=float(task.v),source=float(source_loss.v),reconstruct=[float(c.v) for c in aux]);assert loss.v.dtype==dtype
    g={}
    if grad:
        assert loss is not None;loss.backward(tick)
        for k,v in p.items():g[k]=v.g if v.g is not None else np.zeros_like(v.v)
    return dict(scores=z.v.copy(),source=src.v.copy(),state=next_state,anchors=anchors,keys=all_keys,hidden=out.v.copy(),stats=stats,details=details,loss=None if loss is None else float(loss.v),grad=g)

def adam(params,g,m,v,step,rate):
    assert step>=1 and params.keys()==g.keys()==m.keys()==v.keys()
    norm2=sum(float(np.vdot(a,a)) for a in g.values());assert np.isfinite(norm2);scale=min(1.,1.0/np.sqrt(norm2+1e-20))
    for k,x in params.items():
        z=g[k]*float(scale);m[k]*=.9;m[k]+=.1*z;v[k]*=.999;v[k]+=.001*z*z
        x-=rate*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1.e-8)
    return float(np.sqrt(norm2))

