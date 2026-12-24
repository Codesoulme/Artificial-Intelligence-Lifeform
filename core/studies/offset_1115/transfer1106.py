import numpy as np
ARMS=('teacher','public','full','half','mismatch','initial','swap')


def teach(x,b,y,inv):
    z=x[:,:,:64];assert np.all(np.linalg.matrix_rank(z)==16)
    w=np.linalg.pinv(z)@(np.eye(4)[y]-b)@inv
    return w.astype('f')


def move(raw,features,teacher):
    # Public operator receives only the old representations. No personal key is used here.
    old=raw.reshape(-1,96);sp=old[:,64:];fp=old[:,:64]
    mat=np.linalg.pinv(sp)@fp;wrong=np.linalg.pinv(sp)@np.roll(fp,1,axis=0)
    out=dict(public=mat@teacher,mismatch=wrong@teacher)
    for key,n in (('full',16),('half',8)):
        s=features[:,:n,64:];f=features[:,:n,:64];out[key]=np.linalg.pinv(s)@(f@teacher)
    return {k:v.astype('f') for k,v in out.items()},mat


def actual(p,slow,net,q,delta,fast,tick):
    chunks=[]
    for j in range(0,len(q),2):
        tick();s=slice(j,j+2);personal=slow.initial(p,2);state=net.start(p,2)
        if fast:state['m4.F2']+=delta[s]
        elif delta is not None:
            for r in range(2):personal[f'm4.P{r}b']+=delta[s,r*16:r*16+16]
        chunks.append(slow.forward(p,personal,state,q[s]))
    return np.concatenate(chunks)


def stats(y,z,moves,teacher,features,b,r,mat,old,tick):
    rng=np.random.default_rng(110600);draw=rng.integers(16,size=(4000,16));pair=rng.integers(8,size=(4000,8))
    def ci(a,swap=False):
        x=a.reshape(8 if swap else 16,-1).mean(1);return [float(x.mean()),*np.quantile(x[pair if swap else draw].mean(1),[.025,.975]).tolist()]
    hit={k:(z[k].argmax(-1)==y).astype(float) for k in ARMS};norm={};errors={};flips={}
    for k in ARMS:
        tick();projected=b
        if k!='initial':
            if k=='teacher':x=features[:,:,:64];d=teacher
            else:x=features[:,:,64:];d=moves[k] if k!='swap' else moves['public'][np.arange(16)^1]
            projected=b+x@d@r;norm[k]=np.quantile(np.linalg.norm(d.astype(float),axis=(1,2)),[0,.5,1]).tolist()
        scale=(z[k]*projected).sum(-1,keepdims=True)/np.square(projected).sum(-1,keepdims=True);assert np.all(scale>0)
        errors[k]=float(np.abs(z[k]-scale*projected).max());flips[k]=int(np.sum(z[k].argmax(-1)!=projected.argmax(-1)))
    loss=ci(hit['teacher']-hit['public']);gain=ci(hit['public']-hit['initial']);swap=ci(hit['public']-hit['swap'],True)
    fit={}
    for name,v in [('source',old),('target',features)]:
        fit[name]=float(np.linalg.norm(v[:,:,64:]@mat-v[:,:,:64])/np.linalg.norm(v[:,:,:64]))
    passed=bool(min(hit[k].mean() for k in ('teacher','public'))>=.9 and loss[2]<.05 and min(gain[1],swap[1])>.1)
    return dict(passed=passed,counts={k:int(v.sum()) for k,v in hit.items()},seen=int(hit['half'][:,:8].sum()),unseen=int(hit['half'][:,8:].sum()),loss=loss,gain=gain,swap=swap,norm=norm,errors=errors,flips=flips,relative=fit)
