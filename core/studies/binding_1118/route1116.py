import time
import numpy as np
from stream1109 import ci,N
from train import project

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

def teach(bank,values,tick):
    x,b,r=(bank[k] for k in ('x','b','r'));q=basis(r);read=q.T@r
    w=np.zeros((N,96,3),'f');table=np.full((N,96),-1,'i1');trace=[];norm=[];cost=[]
    for lesson in values:
        tick();row,col=np.where(lesson>=0);y=lesson[row,col];start=time.perf_counter_ns()
        w[row,col]=write_rows(x[col],b[col],read,y);length=np.linalg.norm(w.astype(float),axis=(1,2))
        w=(w*np.minimum(1,3.59999/np.maximum(length,1.e-12))[:,None,None]).astype('f')
        mid=time.perf_counter_ns();table[row,col]=y;end=time.perf_counter_ns()
        cost.append([mid-start,end-mid]);norm.append(length);trace.append(w.copy())
    return dict(w=np.stack(trace),table=table,norm=np.stack(norm),cost=np.array(cost))

def forward(p,slow,net,bank,questions,w,tick):
    q=basis(bank['r']);out={};elapsed=[]
    for t,query in questions.items():
        start=time.perf_counter_ns();x=[];b=[]
        for chunk in np.split(query,12):
            tick();xx,bb,f,_=project(p,chunk,net);x.append((xx*f)[:,:,64:]);b.append(bb)
        x=np.concatenate(x);b=np.concatenate(b);j=route(bank,x);out[t+'key']=j
        out[t+'base']=b;mid=time.perf_counter_ns()
        for label,who in (('own',np.arange(N)),('swap',np.arange(N)^1)):
            if label=='swap' and t!='canonical':continue
            coeff=w[who[:,None],j]@q.T;delta=(unit(x)[:,:,:,None]*coeff[:,:,None,:]).astype('f')
            out[t+label+'proj']=b+np.linalg.norm(x,axis=-1,keepdims=True)*(coeff@bank['r'])
            scores=[]
            for u,d in zip(query,delta):
                tick();n=len(u);person=slow.initial(p,n);state=net.start(p,n)
                for k in range(2):person[f'm4.P{k}b']+=d[:,k*16:(k+1)*16]
                scores.append(slow.forward(p,person,state,u[:,None,:]).reshape(n,4))
            out[t+label]=np.stack(scores)
        elapsed.append([mid-start,time.perf_counter_ns()-mid])
    return dict(**out,elapsed=np.array(elapsed))

def stats(bank,trace,z,ix,y,public,unseen):
    w=trace['w'];table=trace['table'];rows=np.arange(N)[:,None];end=y[-1][rows,ix]
    assert np.array_equal(table,y[-1]) and np.max(np.linalg.norm(w.astype(float),axis=(2,3)))<=3.6
    x,b,r=(bank[k] for k in ('x','b','r'));q=basis(r);read=q.T@r
    assert np.array_equal(route(bank,x),np.arange(96))
    pred=(b+np.linalg.norm(x,axis=1)[:,None]*(w@read)).argmax(-1)
    hit=(pred==y).astype(float);prior=np.concatenate([np.zeros_like(hit[:1]),hit[:-1]])
    before=np.concatenate([np.full_like(y[:1],-1),y[:-1]]);new=(y>=0)&(before<0);edit=(before>=0)&(before!=y);stable=(before>=0)&~edit
    def rate(v,m):return ci((v*m).sum((0,2))/m.sum((0,2)))
    scores={};flips=0
    for t in ('canonical','first','second','hold'):
        output=z[t+'own'].argmax(-1);key=z[t+'key'];base=z[t+'base'].argmax(-1)
        flips+=int((output!=z[t+'ownproj'].argmax(-1)).sum())
        if t=='hold':continue
        val=table[rows,key];answer=np.where(val>=0,val,base)
        scores[t]=dict(key=int((key==ix).sum()),own=int((output==end).sum()),table=int((answer==end).sum()),missing=int((val<0).sum()))
    output=z['canonicalown'].argmax(-1);assert np.array_equal(pred[-1][rows,ix],output)
    acc=(output==end).mean(1);init=ci(acc-(public.argmax(-1)==end).mean(1));swap=ci(acc-(z['canonicalswap'].argmax(-1)==end).mean(1),True)
    change=int((z['holdown'].argmax(-1)!=unseen.argmax(-1)).sum());loss=rate(prior-hit,stable)
    fresh=rate(hit,new);correct=rate(hit,edit)
    good=flips==0 and min(acc.mean(),fresh[0],correct[0])>=.9 and loss[2]<.05 and min(init[1],swap[1])>.1 and change<.05*end.size
    return dict(passed=bool(good),scores=scores,changed=change,flips=flips,final=ci(acc),initial=init,swap=swap,new=fresh,edit=correct,loss=loss,limited=(trace['norm']>3.59999).sum(1).tolist(),norm=np.quantile(trace['norm'][-1],[0,.5,1]).tolist(),ms=(trace['cost'].sum(0)/1e6).tolist(),read_ms=(z['elapsed']/1e6).tolist())
