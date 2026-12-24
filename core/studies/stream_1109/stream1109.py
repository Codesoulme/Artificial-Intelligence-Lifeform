import numpy as np
import time
ARMS=('split','single','table','local','cap')
N=24


def make():
    rng=np.random.default_rng(110900);ix=rng.random((N,96)).argsort(1)[:,:24];cur=np.full((N,96),-1,int);keys=[];values=[];truth=[]
    for t in range(6):
        m=np.zeros_like(cur,bool);rows=np.arange(N)[:,None];m[rows,ix[:,4*t:4*t+4]]=True
        if t:m[rows,ix[rows,rng.random((N,t*4)).argsort(1)[:,:2]]]=True
        v=np.where(cur<0,rng.integers(4,size=cur.shape),(cur+rng.integers(1,4,size=cur.shape))%4)
        cur[m]=v[m];keys.append(m);values.append(np.where(m,v,-1));truth.append(cur.copy())
    return dict(ix=ix,keys=np.stack(keys),values=np.stack(values),truth=np.stack(truth))


def capture(z):
    top=z.argmax(-1);return np.where(np.linalg.norm(z-np.eye(4)[top],axis=-1)<=.001,top,-1)


def limit(v):return (v*min(1.,3.59999/max(np.linalg.norm(v),1e-12))).astype('f')


def solve(x,base,ys,inv):
    m=ys>=0
    if not m.any():return np.zeros((x.shape[1],64),'f')
    return (np.linalg.pinv(x[m])@(np.eye(4)[ys[m]]-base[m])@inv).astype('f')


def consolidate(a,slow,fast):
    x,b,r,inv=a;z=b+x[:,64:]@slow@r;old=capture(z);new=capture(z+x[:,:64]@fast@r)
    return solve(x[:,64:],b,np.where(new>=0,new,old),inv)


def step(a,k,slow,table,lesson):
    x,b,r,inv=a;fast=None
    if k in ('split','cap'):
        fast=solve(x[:,:64],b+x[:,64:]@slow@r,lesson,inv)
        if k=='cap':fast=limit(fast)
        nxt=consolidate(a,slow,fast)
        if k=='cap':nxt=limit(nxt)
    elif k=='local':nxt=slow+solve(x[:,64:],b+x[:,64:]@slow@r,lesson,inv)
    else:
        old=table if k=='table' else capture(b+x[:,64:]@slow@r)
        now=np.where(lesson>=0,lesson,old)
        if k=='table':table=now.astype('i1')
        nxt=solve(x[:,64:],b,now,inv)
    return nxt,table,fast


def simulate(bank,d,tick):
    x,b,r=(bank[k] for k in ('x','b','r'));a=x,b,r,np.linalg.pinv(r);out={};cost=np.zeros((len(ARMS),6,N))
    for k in ARMS:
        out[k]=np.zeros((6,N,32,64),'f')
        if k in ('split','cap'):out[k+'fast']=np.zeros((6,N,64,64),'f')
    tables=np.full((N,96),-1,'i1');rng=np.random.default_rng(110901)
    for t in range(6):
        for j in range(N):
            tick();lesson=d['values'][t,j].astype('i1');assert np.array_equal(lesson>=0,d['keys'][t,j])
            for h in rng.permutation(len(ARMS)):
                k=ARMS[h];prior=out[k][t-1,j] if t else np.zeros((32,64),'f');tab=tables[j] if k=='table' else None
                start=time.perf_counter_ns();u,tab,f=step(a,k,prior,tab,lesson);cost[h,t,j]=time.perf_counter_ns()-start
                out[k][t,j]=u
                if tab is not None:tables[j]=tab
                if f is not None:out[k+'fast'][t,j]=f
    return out,cost


def ci(v,paired=False):
    n=12 if paired else 24;v=v.reshape(n,-1).mean(1);i=np.random.default_rng(110902).integers(n,size=(4000,n))
    return [float(v.mean()),*np.quantile(v[i].mean(1),[.025,.975]).tolist()]


def stats(bank,d,w,cost,reads):
    x,b,r=(bank[k] for k in ('x','b','r'));y=d['truth'];before=np.concatenate([np.full_like(y[:1],-1),y[:-1]]);active=y>=0;new=active&(before<0);edit=(before>=0)&(y!=before);stable=(before>=0)&~edit
    assert new.sum()==24*N and edit.sum()==10*N and np.array_equal(d['keys'],new|edit)
    ix=d['ix'];rows=np.arange(N)[:,None];end=y[-1][rows,ix];acc={k:(v.argmax(-1)==end).mean(1) for k,v in reads.items()};report={}
    def rates(v,m):return (v*m).sum((0,2))/m.sum((0,2))
    for h,k in enumerate(ARMS):
        z=b+x[:,64:]@w[k]@r;hit=(z.argmax(-1)==y).astype(float);prev=np.concatenate([np.zeros_like(hit[:1]),hit[:-1]])
        decoded=capture(z);pred=z[-1][rows,ix].argmax(-1);flips=int((pred!=reads[k].argmax(-1)).sum())
        norm=np.linalg.norm(w[k].astype(float),axis=(2,3));rec=dict(final=ci(acc[k]),new=ci(rates(hit,new)),edit=ci(rates(hit,edit)),loss=ci(rates(prev-hit,stable)),forgot=int(((prev>hit)&stable).sum()),unknown=int(((decoded>=0)&~active).sum()),missing=int(((decoded<0)&active).sum()),wrong=int(((decoded>=0)&active&(decoded!=y)).sum()),flips=flips,median_us=float(np.median(cost[h])/1000),sum_ms=float(cost[h].sum()/1e6),norm=[float(np.median(norm[-1])),float(norm.max())])
        if k in ('split','cap'):
            old=np.concatenate([np.broadcast_to(b,z[:1].shape),z[:-1]]);p=old+x[:,:64]@w[k+'fast']@r;pre=(p.argmax(-1)==y).astype(float)
            rec.update(clear=ci(rates(pre-hit,new|edit)),pre_old=ci(rates(pre,stable)),pre_new=ci(rates(pre,new|edit)),fast_max=float(np.linalg.norm(w[k+'fast'].astype(float),axis=(2,3)).max()))
        report[k]=rec
    diffs={k:ci(acc['split']-v,k=='swap') for k,v in acc.items() if k!='split'};s=report['split']
    ok=min(s[k][0] for k in ('final','new','edit'))>=.9 and max(s[k][2] for k in ('loss','clear'))<.05 and min(diffs[k][1] for k in ('initial','swap'))>.1
    return dict(passed=bool(ok),results=report,diffs=diffs,acc={k:float(v.mean()) for k,v in acc.items()},same={k:bool(np.array_equal(w['split'],w[k])) for k in ('single','table')})
