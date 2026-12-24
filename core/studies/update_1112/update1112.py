import numpy as np
import time
from stream1109 import ci,N
from margin import solve
ARMS=('mask','table','local','white')

def lessons():
    rng=np.random.default_rng(111200);ix=rng.random((N,96)).argsort(1)[:,:24]
    cur=np.full((N,96),-1,'i1');values=[];truth=[];r=np.arange(N)[:,None]
    for t in range(6):
        m=np.zeros_like(cur,bool);m[r,ix[:,4*t:4*t+4]]=True
        if t:m[r,ix[r,rng.random((N,4*t)).argsort(1)[:,:2]]]=True
        v=np.where(cur<0,rng.integers(4,size=cur.shape),(cur+rng.integers(1,4,size=cur.shape))%4)
        cur[m]=v[m];values.append(np.where(m,cur,-1).astype('i1'));truth.append(cur.copy())
    return dict(ix=ix,values=np.stack(values),truth=np.stack(truth))

def whitening(x):
    g=x.T@x;v,u=np.linalg.eigh(g)
    return (u/np.sqrt(v+np.trace(g)/32000))@u.T

def update(k,a,prior,state,lesson,tick):
    x,b,r,white=a
    if k in ('local','white'):
        y=lesson;bias=b+x@prior@r;start=prior
    else:
        if k=='mask':
            valid=np.unpackbits(state,axis=1).astype(bool)
            old=np.where(valid,(b+x@prior@r).argmax(-1),-1)
        else:old=state
        y=np.where(lesson>=0,lesson,old)
        state=np.packbits(y>=0,axis=1) if k=='mask' else y.astype('i1')
        bias=np.broadcast_to(b,(N,96,4));start=0
    row,col=np.where(y>=0);targets=y[row,col].reshape(N,-1)
    assert np.all((y>=0).sum(1)==targets.shape[1])
    design=x[col].reshape(N,-1,32)
    if k=='white':design=design@white
    d,_,_,_,_=solve(design,bias[row,col].reshape(N,-1,4),r,targets,.05,tick)
    u=start+(white@d if k=='white' else d)
    norm=np.linalg.norm(u,axis=(1,2))
    return (u*np.minimum(1.,3.59999/np.maximum(norm,1e-12))[:,None,None]).astype('f'),state,norm

def simulate(bank,values,tick):
    a=tuple(bank[k] for k in ('x','b','r','white'))
    w={k:np.zeros((6,N,32,64),'f') for k in ARMS}
    state=dict(mask=np.zeros((N,12),'u1'),table=np.full((N,96),-1,'i1'))
    cost=np.empty((4,6));norm=np.empty((4,6,N));rng=np.random.default_rng(111201)
    for t,lesson in enumerate(values):
        for j in rng.permutation(4):
            tick();k=ARMS[j];prior=w[k][t-1] if t else np.zeros_like(w[k][0]);start=time.perf_counter_ns()
            w[k][t],state[k],norm[j,t]=update(k,a,prior,state.get(k),lesson,tick)
            cost[j,t]=(time.perf_counter_ns()-start)/1e6
    return dict(**w,norm=norm,mask_end=state['mask'],table_end=state['table']),cost

def stats(bank,d,w,cost,z):
    x,b,r=(bank[k] for k in ('x','b','r'));y=d['truth'];ix=d['ix'];rows=np.arange(N)[:,None]
    before=np.concatenate([np.full_like(y[:1],-1),y[:-1]]);new=(y>=0)&(before<0);edit=(before>=0)&(y!=before);stable=(before>=0)&~edit
    assert new.sum()==24*N and edit.sum()==10*N and stable.sum()==50*N
    assert np.array_equal(np.unpackbits(w['mask_end'],axis=1),y[-1]>=0) and np.array_equal(w['table_end'],y[-1])
    end=y[-1][rows,ix];acc={k:(v.argmax(-1)==end).mean(1) for k,v in z.items()};report={}
    def rates(v,m):return ci((v*m).sum((0,2))/m.sum((0,2)))
    for j,k in enumerate(ARMS):
        assert np.max(np.linalg.norm(w[k].astype(float),axis=(2,3)))<=3.6
        pred=(b+x@w[k]@r).argmax(-1);hit=(pred==y).astype(float);prev=np.concatenate([np.zeros_like(hit[:1]),hit[:-1]])
        flips=int((pred[-1][rows,ix]!=z[k].argmax(-1)).sum())
        report[k]=dict(correct=int((z[k].argmax(-1)==end).sum()),final=ci(acc[k]),new=rates(hit,new),edit=rates(hit,edit),loss=rates(prev-hit,stable),forgot=int(((prev>hit)&stable).sum()),prior_wrong=int(((prev==0)&stable).sum()),flips=flips,limited=(w['norm'][j]>3.59999).sum(1).tolist(),median=np.median(w['norm'][j],axis=1).tolist(),ms=cost[j].tolist(),total_ms=float(cost[j].sum()),miss=((hit==0)&(y>=0)).sum((1,2)).tolist())
    diff={k:ci(acc['mask']-v,k=='swap') for k,v in acc.items() if k!='mask'};s=report['mask']
    ok=min(s[k][0] for k in ('final','new','edit'))>=.9 and s['loss'][2]<.05 and min(diff[k][1] for k in ('initial','swap'))>.1 and all(a['flips']==0 for a in report.values())
    return dict(passed=bool(ok),results=report,diffs=diff,same=np.all(w['mask']==w['table'],axis=(2,3)).sum(1).tolist())
