import numpy as np

def solve(X,b,R,y,margin,tick):
    # For every wrong column c, X_i @ D @ (R_y-R_c) must exceed rhs.
    n,m,d=X.shape;wrong=np.broadcast_to(np.arange(4),(n,m,4));wrong=wrong[wrong!=y[...,None]].reshape(n,m,3)
    diff=np.eye(4)[y][:,:,None,:]-np.eye(4)[wrong];right=diff@R.T
    target=margin-(diff*b[:,:,None,:]).sum(3);rhs=target.reshape(n,-1,1)
    inner=right.reshape(n,3*m,-1);G=(inner@inner.transpose(0,2,1))*np.repeat(np.repeat(X@X.transpose(0,2,1),3,axis=1),3,axis=2)
    length=np.sqrt(np.diagonal(G,axis1=1,axis2=2))[:,:,None];M=G/(length*length.transpose(0,2,1));L=np.linalg.eigvalsh(M)[:,-1,None,None];v=prev=np.zeros_like(rhs);z=1
    for i in range(6000):
        if not i%100:tick()
        new=np.maximum(0,v+(rhs/length-M@v)/L);zn=(1+np.sqrt(1+4*z*z))/2
        v=new+(z-1)/zn*(new-prev);prev=new;z=zn
    lam=(prev/length).reshape(n,m,3);D=X.transpose(0,2,1)@np.einsum('nmc,nmck->nmk',lam,right)
    norm=np.linalg.norm(D,axis=(1,2));bound=(target*lam).sum((1,2))/norm
    gaps=((b+X@D@R)[:,:,None,:]*diff).sum(-1)
    return D,lam,bound,norm,gaps.min((1,2))

def adapt(train,truth,test):
    # Standardize only with training-pair statistics.
    x=train.reshape(-1,36);m=x.mean(0);scale=x.std(0)+1.e-8;a=(x-m)/scale;targets=truth.reshape(-1,36);center=targets.mean(0)
    w=np.linalg.solve(a.T@a+.001*np.eye(36),a.T@(targets-center));return center+((test-m)/scale)@w

def paired(old,mask,raw):
    tokens=old[mask[old]].reshape(16,16,3);out=np.broadcast_to(raw[:,:1,:1],raw.shape).copy()
    for j,positions in enumerate(([0,5,6],[0,2,3])):
        for k,index in enumerate(positions):out[j,:,:,index]=tokens[:,:,k]
        assert np.array_equal(out[j][mask[out[j]]].reshape(16,16,3),tokens)
    return out
