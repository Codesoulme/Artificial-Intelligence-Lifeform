import numpy as np
from retrieve1107 import remap,distance
KINDS=('gradient','variable')


def lessons():
    rng=np.random.default_rng(110800);counts=np.repeat([4,12,20,24],8);keep=np.arange(24)<counts[:,None]
    ix=rng.random((32,96)).argsort(1)[:,:24];ix=np.where(keep,ix,ix[:,:1])
    return dict(ix=ix,keep=keep,y=rng.integers(4,size=ix.shape),margin=rng.uniform(.5,2.,(*ix.shape,1)),offset=rng.normal(size=(*ix.shape,1)))


def teach(a,d,tick):
    x,b,r=(a[k] for k in ('x','b','r'));inv=np.linalg.pinv(r);out={k:[] for k in KINDS}
    for j in range(0,32,8):
        s=slice(j,j+8);n=int(d['keep'][j].sum());ix=d['ix'][s,:n];u=x[ix,:64];base=b[ix];hot=np.eye(4)[d['y'][s,:n]]
        goal=hot*d['margin'][s,:n]+d['offset'][s,:n];out['variable'].append(np.linalg.pinv(u)@(goal-base)@inv)
        step=2./np.linalg.norm(u,ord=2,axis=(1,2))[:,None,None]**2
        v=np.zeros((8,64,4));old=v.copy()
        for t in range(256):
            if t%32==0:tick()
            h=v+(t/(t+3.))*(v-old);z=base+u@h;p=np.exp(z-z.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
            old,v=v,h-step*(u.transpose(0,2,1)@(p-hot))
        out['gradient'].append(v@inv)
    return {k:np.concatenate(v).astype('f') for k,v in out.items()}


def pursue(atoms,target,tick):
    chosen=np.zeros((len(target),len(atoms)),bool);left=[]
    for j,z in enumerate(target):
        tick();basis=atoms.copy();res=z.copy();scale=max(np.linalg.norm(z),1e-16)
        for _ in range(32):
            if np.linalg.norm(res)<=.001*scale:break
            lens=np.linalg.norm(basis,axis=1);score=np.linalg.norm(basis@res,axis=1)/np.maximum(lens,1e-14)
            score[chosen[j]|(lens<1.e-13)]=-1;ix=score.argmax();assert score[ix]>=0
            chosen[j,ix]=True;v=basis[ix]/lens[ix];res-=np.outer(v,v@res);basis-=np.outer(basis@v,v)
        left.append(np.linalg.norm(res)/scale)
    return chosen,np.array(left)


def recover(a,w,tick):
    x,b,r=(a[k] for k in ('x','b','r'));f=x[:,:64];u,s,vt=np.linalg.svd(f,full_matrices=False);assert s[-1]>0
    selected={};moves={}
    for k in KINDS:
        z=w[k]@r;white=(vt@z)/s[:,None];m,res=pursue(u,white,tick);raw,_=pursue(f,z,tick);oh=distance(b+f@z)<=.001
        for name,mask in [('white',m),('raw',raw),('one',oh)]:
            moves[k+name]=remap(x,w[k],mask);selected[k+name]=mask
        selected[k+'remain']=res
    return moves,selected


def truth(d):
    truth=np.zeros((32,96),bool);truth[np.arange(32)[:,None],d['ix']]=True;assert np.array_equal(truth.sum(1),d['keep'].sum(1));return truth


def reference(a,d,w):return {k+'oracle':remap(a['x'],w[k],truth(d)) for k in KINDS}


def interval(v,paired=False):
    rng=np.random.default_rng(110801);n=4 if paired else 8
    x=v.reshape(4,n,-1).mean(-1);idx=rng.integers(n,size=(4000,4,n))
    return [float(v.mean()),*np.quantile(x[np.arange(4)[:,None],idx].mean((1,2)),[.025,.975]).tolist()]


def stats(a,d,w,moves,sel,oracle,actual,tick):
    x,b,r=(a[k] for k in ('x','b','r'));ix=d['ix'];valid=d['keep'];key=truth(d);out={}
    def detail(z):return [float(z.mean()),*z.reshape(4,8).mean(1).tolist()]
    for k in KINDS:
        tick();pr={'initial':b[ix],k:b[ix]+x[ix,:64]@w[k]@r};hit={};masks={};err=[];miss={}
        for name in ('white','raw','one','oracle','swap'):
            if name=='oracle':delta=oracle[k+name]
            elif name=='swap':delta=moves[k+'white'][np.arange(32)^1]
            else:
                delta=moves[k+name];picked=sel[k+name];tp=(picked&key).sum(1);fp=(picked&~key).sum(1)
                masks[name]=dict(tp=int(tp.sum()),fp=int(fp.sum()),recall=detail(tp/key.sum(1)),false=detail(fp/(~key).sum(1)),exact=detail((key==picked).all(1)))
            pr[k+name]=b[ix]+x[ix,64:]@delta@r
        for name,z in pr.items():
            if name in actual:
                miss[name]=int(((z.argmax(-1)!=actual[name].argmax(-1))&valid).sum());z=actual[name]
            hit[name]=((z.argmax(-1)==d['y'])&valid).sum(1)/valid.sum(1)
        for j,m in enumerate(key):
            f=x[m,:64];z=w[k][j].astype(float);err.append(np.linalg.norm(z-np.linalg.pinv(f)@(f@z))/np.linalg.norm(z))
        main=hit[k+'white'];loss=interval(hit[k]-main);gain=interval(main-hit['initial']);swap=interval(main-hit[k+'swap'],True);q=masks['white']
        ok=min(main.mean(),hit[k].mean())>=.9 and q['recall'][0]>=.95 and q['false'][0]<=.01 and loss[2]<.05 and min(gain[1],swap[1])>.1
        out[k]=dict(passed=bool(ok),accuracy={s:detail(v) for s,v in hit.items()},retrieval=masks,loss=loss,gain=gain,swap=swap,max_error=float(max(err)),flips=miss,remain=detail(sel[k+'remain']),norm=[float(np.median(np.linalg.norm(v,axis=(1,2)))) for v in (w[k],moves[k+'white'],oracle[k+'oracle'])])
    return dict(results=out,condition=float(np.linalg.cond(x[:,:64])),passed=out['gradient']['passed'])
