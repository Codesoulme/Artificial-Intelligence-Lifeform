import numpy as np
from binding1118 import STYLE,counts,matrix
HELD=(('请给@答复','把结果告诉@','@正等着你的答案','请解答@的问题'),('不要回答@的提问','@没有要求答复','只是在说@问过什么','不用给@任何答案'))
METHODS=('active','margin','variance')

def dataset(seed):
    def flatten(pair):return [s for group in pair for s in group]
    old,mixed,pool,held=map(flatten,(*STYLE,HELD));assert len(set(old+mixed+pool+held))==32
    order=np.random.default_rng(seed).permutation(8);pool=[pool[j] for j in order]
    vocab={v:i for i,v in enumerate(sorted(set().union(*(counts(t,3).keys() for t in old+pool))))}
    x=matrix(old+mixed+pool+held,vocab,3);y=np.tile(np.repeat([1.,-1.],4),4);y[16:24]=y[16:24][order]
    return x,y,np.array(pool)

def init(a,y):
    inv=np.linalg.inv(a.T@a+.5*np.eye(a.shape[1]));return inv@a.T@y,inv

def feedback(w,inv,x,y):
    u=inv@x;d=1+x@u
    return w+u*((y-x@w)/d),inv-np.outer(u,u)/d

def choose(w,inv,pool,seen,method):
    score=np.abs(pool@w);var=np.sum((pool@inv)*pool,axis=1)
    assert var.min()>0
    utility={'active':score/np.sqrt(var),'margin':score,'variance':-var}[method]
    return int(np.argmin(np.where(seen,np.inf,utility)))

def trajectory(x,teacher,method):
    a=x[:8];pool=x[16:24];w,inv=init(a,teacher(np.arange(8)));seen=np.zeros(8,bool);log=[0];weights=[w]
    for _ in range(8):
        j=choose(w,inv,pool,seen,method);assert not seen[j];seen[j]=True
        w,inv=feedback(w,inv,pool[j],teacher(16+j));log.append(log[-1]|(1<<j));weights.append(w)
    return np.array(log),np.stack(weights)

def runtrain(i,tick):
    x,y,pool=dataset(111900+i);out=dict(pool=pool)
    for k in METHODS:
        asked=[]
        def teacher(index):
            if np.ndim(index)==0:asked.append(int(index)-16)
            else:assert np.array_equal(index,np.arange(8))
            return y[index]
        tick();log,w=trajectory(x,teacher,k);assert sorted(asked)==list(range(8))
        out[k+'log']=log;out[k+'order']=np.array(asked);out[k+'w']=w
    return out

def enumerate_all(i,tick):
    x,y,_=dataset(111900+i);out=[];error=[];ids=np.arange(8);w0,p0=init(x[:8],y[:8])
    for m in range(256):
        if m%16==0:tick()
        take=ids[(m&(1<<ids))!=0]+16;index=np.r_[ids,take];v=x[index]
        direct=x@v.T@np.linalg.solve(v@v.T+.5*np.eye(len(v)),y[index]);w=w0;inv=p0
        for j in take:w,inv=feedback(w,inv,x[j],y[j])
        error.append(np.abs(x@w-direct).max());out.append(direct)
    assert max(error)<1.e-8
    return dict(scores=np.stack(out),error=np.array(error))

def metrics(z,y):
    # All ordered positive/negative and negative/negative pairs, with repetition.
    p=z[:,y>0]>0;n=z[:,y<0]>0
    right=(p[:,:,None]&~n[:,None,:]).mean((1,2));other=(~p[:,:,None]&n[:,None,:]).mean((1,2))
    wrong=(n[:,:,None]!=n[:,None,:]).mean((1,2))
    return np.stack([right,wrong,other,(z>0).__eq__(y>0).mean(1)],axis=-1)

def summarize(i,m,d):
    x,y,pool=dataset(111900+i);np.testing.assert_array_equal(pool,m['pool']);z=d['scores'];masks=(np.arange(256)[:,None]&(1<<np.arange(8)))!=0
    budget=masks.sum(1);exact=np.tile(z[0],(256,1));exact[:,16:24]=np.where(masks,y[16:24],exact[:,16:24])
    def blocks(v):return np.stack([metrics(v[:,j:j+8],y[j:j+8]) for j in range(0,32,8)],axis=1)
    a=blocks(z);e=blocks(exact);curves={};random=np.stack([a[budget==b].mean(0) for b in range(9)])
    for k in METHODS:
        log=m[k+'log'];np.testing.assert_allclose(m[k+'w']@x.T,z[log],atol=1.e-8)
        unseen=~masks[log[:-1]];hit=(z[log[:-1],16:24]>0)==(y[16:24]>0)
        curves[k]=dict(order=pool[m[k+'order']].tolist(),scores=a[log].tolist(),unseen=((hit&unseen).sum(1)/unseen.sum(1)).tolist(),exact=e[log].tolist())
    target=a[m['activelog'][4]];eligible=(a[:,2:,0].min(1)>=.9)&(a[:,2:,1].max(1)<.05)&((a[0,:2,0]-a[:,:2,0]).max(1)<.05)
    success=bool(eligible[m['activelog'][4]] and target[2,0]>random[4,2,0])
    best=[float(a[budget==b,2,0].max()) for b in range(9)]
    return dict(passed=success,curves=curves,random=random.tolist(),best=best,eligible=[int(eligible[budget==b].sum()) for b in range(9)],error=float(d['error'].max()))
