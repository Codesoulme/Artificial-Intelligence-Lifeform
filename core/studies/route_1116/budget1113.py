import numpy as np
import time
from margin import solve
from stream1109 import ci,N
ARMS=('mask','table')
CAP=3.59999

def design(bank,targets):
    row,col=np.where(targets>=0);y=targets[row,col].reshape(N,-1)
    assert np.all((targets>=0).sum(1)==y.shape[1])
    x=bank['x'][col].reshape(N,-1,32);b=bank['b'][col].reshape(N,-1,4)
    other=np.broadcast_to(np.arange(4),(*y.shape,4));other=other[other!=y[...,None]].reshape(N,-1,3)
    diff=np.eye(4)[y][:,:,None,:]-np.eye(4)[other]
    rhs=.05-(b[:,:,None,:]*diff).sum(-1)
    return x,b,y,diff,rhs

def optimize(bank,targets,tick):
    x,b,y,diff,rhs=design(bank,targets);basis,read=np.linalg.qr(bank['r'])
    # Each constraint row is the outer product of one feature and a class contrast.
    right=(diff@read.T).reshape(N,-1,4)
    a=(np.repeat(x,3,axis=1)[:,:,:,None]*right[:,:,None,:]).reshape(N,-1,128)
    rhs=rhs.reshape(N,-1,1);g=a@a.transpose(0,2,1)
    eig=np.linalg.eigvalsh(g);L=eig[:,-1,None,None]
    v=prev=np.zeros((N,128,1));z=1.;at=a.transpose(0,2,1)
    def loss(w):return .5*np.square(np.maximum(0,rhs-a@w)).sum((1,2))
    def grad(w):return -at@np.maximum(0,rhs-a@w)
    rng=np.random.default_rng(111300);direction=rng.normal(size=v.shape);direction/=np.linalg.norm(direction)
    step=1.e-6;err=np.abs((loss(step*direction)-loss(-step*direction))/(2*step)-(direction*grad(v)).sum((1,2))).max()
    assert err<1.e-5
    for t in range(3000):
        if t%100==0:tick()
        u=v-grad(v)/L
        u*=np.minimum(1.,CAP/np.maximum(1.e-12,np.linalg.norm(u,axis=1,keepdims=True)))
        nz=.5*(1+np.sqrt(1+4*z*z));v=u+((z-1)/nz)*(u-prev);prev=u;z=nz
    w=(prev.reshape(N,32,4)@basis.T).astype('f')
    assert np.max(np.linalg.norm(w.astype(float),axis=(1,2)))<=3.6
    true=(diff*(x@w@bank['r'])[:,:,None,:]).sum(-1)
    np.testing.assert_allclose(true.reshape(N,-1,1),a@prev,atol=2.e-6)
    f=loss(prev);grad_end=grad(prev)
    certificate=(grad_end*prev).sum((1,2))+CAP*np.linalg.norm(grad_end,axis=(1,2))
    assert np.min(certificate)>-1.e-8
    return w,f,certificate,err

def lower(bank,targets,tick):
    x,b,y,diff,rhs=design(bank,targets);r=bank['r'];out=[]
    for margin in (0.,.05):
        d,lam,bound,norm,gap=solve(x,b,r,y,margin,tick);assert np.all(lam>=0)
        weights=np.sum(lam[:,:,:,None]*diff,axis=2)
        mat=x.transpose(0,2,1)@weights@r.T
        np.testing.assert_allclose(mat,d,atol=1.e-7)
        value=(margin*lam.sum((1,2))-(weights*b).sum((1,2)))/np.linalg.norm(mat,axis=(1,2))
        np.testing.assert_allclose(value,bound,atol=1.e-7)
        out.append(value)
    return np.stack(out)

def simulate(bank,values,tick):
    w={k:np.zeros((6,N,32,64),'f') for k in ARMS};rng=np.random.default_rng(111301)
    mask=np.zeros((N,12),'u1');table=np.full((N,96),-1,'i1');cost=np.empty((2,6))
    losses=np.empty((2,6,N));cert=np.empty_like(losses);check=np.empty_like(cost)
    for t,lesson in enumerate(values):
        for j in rng.permutation(2):
            tick();k=ARMS[j];start=time.perf_counter_ns()
            if k=='mask':
                valid=np.unpackbits(mask,axis=1).astype(bool)
                z=bank['b']+bank['x']@w[k][t-1]@bank['r'] if t else bank['b']
                old=np.where(valid,z.argmax(-1),-1)
                y=np.where(lesson>=0,lesson,old);mask=np.packbits(y>=0,axis=1)
            else:
                table=np.where(lesson>=0,lesson,table).astype('i1');y=table
            w[k][t],losses[j,t],cert[j,t],check[j,t]=optimize(bank,y,tick)
            cost[j,t]=(time.perf_counter_ns()-start)/1e6
    return dict(**w,losses=losses,cert=cert,check=check,table_end=table,mask_end=mask),cost

def stats(bank,d,w,cost,z,prev,bounds):
    x,b,r=(bank[k] for k in ('x','b','r'));y=d['truth'];ix=d['ix'];rows=np.arange(N)[:,None]
    before=np.concatenate([np.full_like(y[:1],-1),y[:-1]]);new=(y>=0)&(before<0);edit=(before>=0)&(y!=before);stable=(before>=0)&~edit
    assert new.sum()==24*N and edit.sum()==10*N and stable.sum()==50*N
    assert np.array_equal(np.unpackbits(w['mask_end'],axis=1),y[-1]>=0) and np.array_equal(w['table_end'],y[-1])
    end=y[-1][rows,ix];acc={k:(v.argmax(-1)==end).mean(1) for k,v in z.items()};report={}
    def rates(v,m):return ci((v*m).sum((0,2))/m.sum((0,2)))
    for j,k in enumerate(ARMS):
        norm=np.linalg.norm(w[k].astype(float),axis=(2,3));assert norm.max()<=3.6
        pred=(b+x@w[k]@r).argmax(-1);hit=(pred==y).astype(float);prior=np.concatenate([np.zeros_like(hit[:1]),hit[:-1]])
        flips=int((pred[-1][rows,ix]!=z[k].argmax(-1)).sum())
        misses=(z[k].argmax(-1)!=end).sum(1)
        if k=='table':assert np.all(misses[bounds[0]>3.60001]>0)
        report[k]=dict(correct=int((z[k].argmax(-1)==end).sum()),final=ci(acc[k]),new=rates(hit,new),edit=rates(hit,edit),loss=rates(prior-hit,stable),forgot=int(((prior>hit)&stable).sum()),flips=flips,edge=(norm>=3.5999).sum(1).tolist(),ms=float(cost[j].sum()),miss=((hit==0)&(y>=0)).sum((1,2)).tolist(),vs_prev=ci(acc[k]-(prev[k].argmax(-1)==end).mean(1)),objective=w['losses'][j].sum(1).tolist(),max_gap=float(w['cert'][j].max()),wrong_people=int((misses>0).sum()))
    diff={k:ci(acc['mask']-v,k=='swap') for k,v in acc.items() if k!='mask'};s=report['mask']
    ok=min(s[k][0] for k in ('final','new','edit'))>=.9 and s['loss'][2]<.05 and min(diff[k][1] for k in ('initial','swap'))>.1 and all(a['flips']==0 for a in report.values())
    return dict(passed=bool(ok),results=report,diffs=diff,same=np.all(w['mask']==w['table'],axis=(2,3)).sum(1).tolist(),infeasible=(bounds>3.60001).sum(1).tolist(),max_bound=bounds.max(1).tolist(),check=float(w['check'].max()))
