"""Vectorized personal slow experts. Leading dimension indexes independent subjects."""
import numpy as np
import spora189 as net
from tape189 import Tensor

def initial(params,n):
    out={k:np.broadcast_to(v,(n,*v.shape)).copy() for k,v in params.items() if '.P' in k}
    assert len(out)==8 and sum(v.size for v in out.values())==8192*n
    return out

def row(d,ix):return {k:v[ix] for k,v in d.items()}
def zeros(d):return {k:np.zeros_like(v) for k,v in d.items()}
def mix(initial,history,reset):
    return {k:np.where(reset[:,0 if k[1]=='2' else 1,None,None],v,history[k]) for k,v in initial.items()}

def probabilities(a):
    e=np.exp(a-a.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)

def forward(params,slow,state,questions,target=None,grad=False):
    n,s,t=questions.shape;dtype=params['tokens'].dtype;end=(questions!=0).sum(2).ravel()-1;assert (end>=0).all();assert not grad or target is not None
    p={k:Tensor(v) for k,v in params.items()};personal={k:Tensor(v,track=grad) for k,v in slow.items()};owners=np.repeat(np.arange(n),s)
    for k,v in personal.items():p[k]=v[owners]
    x=p['tokens'][questions.reshape(n*s,t)]+p['position'][:t];zero=np.zeros((n,s),dtype=dtype);placeholder=np.ones((n,s),int)
    for i in range(1,net.L+1):
        x=net.block(x,p,i)
        if i in net.SITES:x=net.memory(x,p,i,n,s,end,zero,placeholder,zero,state,'exact',None,lambda:None)[0]
    h=net.final_positions(net.norm(x)*p['final'],end).reshape(n,s,net.D);scores=h@p['tokens'][np.arange(1,5)].swap()
    if target is None:return scores.v
    assert target.shape==scores.shape and target.dtype==dtype and np.allclose(target.sum(-1),1.) and target.min()>=0
    shifted=scores.v-scores.v.max(-1,keepdims=True);logp=shifted-np.log(np.exp(shifted).sum(-1,keepdims=True));cost=-(target*logp).sum(-1).mean(1)
    if not grad:return scores.v,cost
    # Each disjoint P receives the mean gradient of its own four questions only.
    g=(np.exp(logp)*target.sum(-1,keepdims=True)-target)/s
    loss=Tensor(cost.sum(),(scores,),lambda scale:scores.addgrad(g*scale));loss.backward()
    return scores.v,cost,{k:v.g for k,v in personal.items()}

def update(p,g,m,v,t,rate=.015):
    norm=np.sqrt(sum(np.square(a).sum((1,2)) for a in g.values())+1e-20);factor=np.minimum(1.,1./norm)[:,None,None];assert np.isfinite(norm).all()
    for k,x in p.items():
        z=g[k]*factor;m[k]*=.9;m[k]+=.1*z;v[k]*=.999;v[k]+=.001*z*z
        x-=rate*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1.e-8)
    return norm
