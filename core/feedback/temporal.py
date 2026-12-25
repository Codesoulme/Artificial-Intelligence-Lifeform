"""T1133 recurrence extended with sample age and refresh status."""
import numpy as np
from recurrent1133 import EYE,softmax,repair

def initialize(seed,linear=False):
    rng=np.random.default_rng(seed)
    return {'a':rng.normal(0,.22,(11,1 if linear else 12)),**({} if linear else {'b':rng.normal(0,.15,12)})}


def model(w,x,old,blank=False):
    p=softmax(old) if not blank else np.full_like(old,.25)
    u=np.concatenate([x,p[:,:,None]-.25],2).reshape(-1,11)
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


