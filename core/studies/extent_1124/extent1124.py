import numpy as np
from route1116 import basis,write_rows,N,unit
from retrieve1107 import vocabulary
GROUPS=('point','all','shift','first','second','union','intersection','random')

def design(ix):
    raw=vocabulary().reshape(96,10);x=raw[ix][:,:,[0,5,6]]
    assert all(len(np.unique(u,axis=0))==24 for u in x)
    rng=np.random.default_rng(112400);a=rng.integers(24,size=N);delta=rng.integers(1,4,size=N)
    return dict(x=x,ix=ix,a=a,delta=delta)

def hypotheses(x,a):
    m=(x==x[np.arange(N),a][:,None,:]).transpose(0,2,1)
    return np.concatenate([(np.arange(24)==a[:,None])[:,None,:],np.ones((N,1,24),bool),m],axis=1)

def world(d,y):
    x=d['x'];a=d['a'];same=x==x[np.arange(N),a][:,None,:];rng=np.random.default_rng(112401)
    rank=rng.random((N,24));rank[np.arange(N),a]=-1
    scopes=np.stack([np.arange(24)==a[:,None],np.ones_like(y,bool),same[:,:,0],same[:,:,1],same[:,:,2],same[:,:,0]|same[:,:,1],same[:,:,0]&same[:,:,1],rank.argsort(1).argsort(1)<12])
    truth=(y[None]+scopes*d['delta'][None,:,None])%4
    return dict(scopes=scopes,truth=truth,old=y)

def infer(h,a,ask,seed,random):
    rng=np.random.default_rng(seed);seen=np.zeros(24,bool);yes=seen.copy();seen[a]=yes[a]=True;valid=np.ones(len(h),bool);trace=[]
    for _ in range(3):
        if not valid.any():break
        p=h[valid].mean(0);gain=p*(1-p);gain[seen]=0.
        if gain.max()==0:break
        choices=np.flatnonzero(~seen) if random else np.flatnonzero(gain==gain.max())
        j=int(rng.choice(choices));changed=ask(j);seen[j]=True;yes[j]=changed;valid&=h[:,j]==changed;trace.append(j)
    must=yes.copy();pending=~seen
    if valid.any():
        must|=h[valid].all(0);pending&=h[valid].any(0)&~h[valid].all(0)
    return must,pending,seen,yes,not valid.any()

def select(d,sim,tick):
    h=hypotheses(d['x'],d['a']);output={}
    for name in ('active','random'):
        data=[]
        for t in range(len(GROUPS)):
            tick();rows=[]
            for j in range(N):
                def ask(k):return bool(sim['truth'][t,j,k]!=sim['old'][j,k])
                must,pending,seen,yes,reject=infer(h[j],d['a'][j],ask,112410+j,name=='random')
                rows.append(np.stack([must,pending,seen,yes,np.full_like(must,reject)]))
            data.append(np.stack(rows))
        output[name]=np.stack(data)
    return output

def projected(bank,ix,w):
    x=bank['x'][ix];b=bank['b'][ix];r=bank['r'];q=basis(r);selected=w[np.arange(N)[:,None],ix]
    return (b+np.linalg.norm(x,axis=-1,keepdims=True)*(selected@(q.T@r))).argmax(-1)

def apply(bank,w,d,sim,moves,tick):
    ix=d['ix'];old=projected(bank,ix,w);r=bank['r'];read=basis(r).T@r;out=dict(before=old)
    for arm in ('active','random','confirmed','oracle'):
        params=[];pred=[];norm=[]
        for t in range(len(GROUPS)):
            tick();v=w.copy();flags=moves['random' if arm=='random' else 'active'][t]
            chosen=flags[:,0] if arm!='confirmed' else flags[:,3]
            if arm=='oracle':chosen=sim['scopes'][t]
            row,col=np.where(chosen);addr=ix[row,col];value=(old[row,col]+d['delta'][row])%4
            known=flags[row,2,col] if arm!='oracle' else np.ones_like(value,bool)
            value[known]=sim['truth'][t,row[known],col[known]]
            v[row,addr]=write_rows(bank['x'][addr],bank['b'][addr],read,value)
            n=np.linalg.norm(v.astype(float),axis=(1,2));norm.append(n)
            v=(v*np.minimum(1.,3.59999/np.maximum(n,1.e-12))[:,None,None]).astype('f')
            assert np.max(np.linalg.norm(v.astype(float),axis=(1,2)))<=3.6
            params.append(v);pred.append(projected(bank,ix,v))
        out[arm+'pred']=np.stack(pred);out[arm+'norm']=np.stack(norm)
        if arm=='active':out['w']=np.stack(params)
    return out

def cold(params,net,slow,bank,d,w,tick):
    from route1116 import route
    from train import project
    q=bank['q'][d['ix']];part=[]
    for chunk in np.split(q,12):
        tick();x,_,f,_=project(params,chunk,net);part.append((x*f)[:,:,64:])
    x=np.concatenate(part);key=route(bank,x);np.testing.assert_array_equal(key,d['ix']);basis_t=basis(bank['r']).T
    scores=[]
    for weights in w:
        rows=[]
        for i,u in enumerate(q):
            tick();n=len(u);p=slow.initial(params,n);coeff=weights[i,key[i]]@basis_t
            delta=(unit(x[i])[:,:,None]*coeff[:,None,:]).astype('f')
            for k in range(2):p[f'm4.P{k}b']+=delta[:,k*16:(k+1)*16]
            rows.append(slow.forward(params,p,net.start(params,n),u[:,None,:]).reshape(n,4))
        scores.append(np.stack(rows))
    return np.stack(scores)

def stats(d,sim,moves,out,z):
    def mean(v,mask):return float(v[mask].mean()) if mask.any() else None
    report={};known=True;extra=True
    for t,k in enumerate(GROUPS):
        truth=sim['truth'][t];change=sim['scopes'][t];before=out['before']==sim['old'];stable=~change&before
        flip=int((out['activepred'][t]!=z[t].argmax(-1)).sum());row=dict(flips=flip,changed=int(change.sum()))
        for arm in ('active','random','confirmed','oracle'):
            flags=moves['random' if arm=='random' else 'active'][t];selected=flags[:,0] if arm!='confirmed' else flags[:,3];seen=flags[:,2]
            if arm=='oracle':selected=change
            pred=z[t].argmax(-1) if arm=='active' else out[arm+'pred'][t];right=pred==truth
            a=dict(correct=mean(right,change),stable_loss=mean(~right,stable),all=float(right.mean()),limited=int((out[arm+'norm'][t]>3.59999).sum()))
            if arm!='oracle':
                pending=flags[:,1] if arm!='confirmed' else ~seen
                a.update(coverage=mean(selected,change),spill=mean(selected,~change),unasked=mean(selected,change&~seen),unasked_count=int((change&~seen).sum()),pending=int(pending.sum()),requests=float(seen.sum(1).mean()-1),rejected=int(flags[:,4,0].sum()),table=float((selected==change).mean()))
            row[arm]=a
        a=row['active'];ok=a['correct']>=.9 and (a['stable_loss'] is None or a['stable_loss']<.05) and flip==0 and a['requests']<=3
        if t<5:known=known and ok
        elif t<7:extra=extra and ok and a['unasked'] is not None and a['unasked']>=.9
        report[k]=row
    return dict(passed=bool(known),transfer=bool(extra),results=report)
