"""Core T1128. Shared numerical routines from T1121, T1107, T1116 and T1112."""
import numpy as np

def sigmoid(x):return 1/(1+np.exp(-x))

def net(x,w,dense,y=None):
    if dense:
        a=w[:18*12].reshape(18,12);h=np.tanh(x@a);v=np.column_stack([h,np.ones(len(h))]);b=w[18*12:];p=sigmoid(v@b)
    else:
        outer=x[:,[0,1,2,3,4,5,6,7,17]];action=x[:,[8,9,10,11,12,13,14,15,17]];state=x[:,16]
        g=sigmoid(outer@w[:9]);u=sigmoid(action@w[9:]);p=state+g*(u-state)
    if y is None:return p
    err=(p-y)/len(y);loss=.5*np.mean((p-y)**2)
    if dense:
        r=err*p*(1-p);grad=np.r_[(x.T@((1-h*h)*b[:12]*r[:,None])).ravel(),v.T@r]
    else:grad=np.r_[outer.T@(err*(u-state)*g*(1-g)),action.T@(err*g*u*(1-u))]
    return loss,grad

def vocabulary():
    names='松竹兰梅柳枫杏梨风雨霜雪河溪山海'
    words='我见到了刚看找到听说别人想问请查一下在哪的是'
    chars='□东南西北'+names+''.join(sorted(set(words)))+'白夜班'
    rows=[shift+'查一下'+a+b+'在哪' for i,a in enumerate(names[:8]) for j,b in enumerate(names[8:]) if (i+j)%4 for shift in ('白班','夜班')]
    raw=np.zeros((96,10),int)
    for row,text in zip(raw,rows,strict=True):row[:len(text)]=[chars.index(ch) for ch in text]
    return raw.reshape(8,12,10)


def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True);assert n.min()>0
    return x/n

def basis(r):
    q,_=np.linalg.qr(r[:,:3]-r[:,3:]);assert q.shape==(64,3)
    return q

def route(bank,x):return (unit(x)@unit(bank['x']).T).argmax(-1)

def write_rows(x,b,r,y):
    wrong=np.broadcast_to(np.arange(4),(len(y),4));wrong=wrong[wrong!=y[:,None]].reshape(-1,3)
    diff=np.eye(4)[y][:,None,:]-np.eye(4)[wrong]
    a=(diff@r.T)*np.linalg.norm(x,axis=1)[:,None,None];rhs=.05-(diff*b[:,None,:]).sum(2)
    out=np.zeros((len(y),3));best=np.where(np.all(rhs<=0,axis=1),0.,np.inf)
    for j in range(1,8):
        m=(j&(1<<np.arange(3)))!=0;am=a[:,m,:]
        lam=np.linalg.solve(am@am.transpose(0,2,1),rhs[:,m,None])
        u=(am.transpose(0,2,1)@lam)[:,:,0];n=np.linalg.norm(u,axis=1)
        keep=(lam.min((1,2))>=-1.e-9)&(((a*u[:,None,:]).sum(2)-rhs).min(1)>=-1.e-8)&(n<best)
        best[keep]=n[keep];out[keep]=u[keep]
    assert np.isfinite(best).all()
    return out

def project(p,words,net):
    n,s,t=words.shape;last=(words!=0).sum(2).ravel()-1
    w={k:net.Tensor(v) for k,v in p.items()};off=np.zeros((n,s),np.float32)
    x=w['tokens'][words.reshape(n*s,t)]+w['position'][:t];state=net.start(p,n)
    for i in range(1,5):
        x=net.block(x,w,i)
        if i not in net.SITES:continue
        if i==4:
            v=net.norm(x);q=net.direction(v@w['m4.q'])*1.6;route=(v@w['m4.router']).softmax()
            features=[net.gelu(q@w['m4.F1']).v]
            for j in range(2):features.append((net.gelu(q@w[f'm4.P{j}a'])*route[:,:,j:j+1]).v)
            bank=np.concatenate(features,-1)[np.arange(n*s),last].reshape(n,s,96)
        x,_,_,_,gate=net.memory(x,w,i,n,s,last,off,np.ones((n,s),int),off,state,'off',None,lambda:None)
    hidden=net.final_positions(x,last).v.reshape(n,s,-1).astype(float)
    coef=net.final_positions(gate,last).v.reshape(n,s,1)
    read=p['final'].astype(float)[:,None]*p['tokens'][1:5].T
    out=p['m4.out']@read;inv=np.linalg.pinv(out);assert np.max(abs(inv@out-np.eye(4)))<1e-9
    scale=np.sqrt((hidden**2).mean(-1,keepdims=True)+1e-5)
    left=bank*coef/scale;offset=hidden@read/scale
    # Invert the common per-block scaling when writing the actual parameters.
    norms=np.array([np.mean(np.linalg.norm(a,axis=2)) for a in (left[:,:,:64],left[:,:,64:])]);assert norms.min()>0
    fac=np.repeat(norms,[64,32]);return left/fac,offset,fac,inv

