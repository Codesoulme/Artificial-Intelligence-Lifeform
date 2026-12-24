import numpy as np
ARMS=('split','joint','slow','fast','recent')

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

def teach(x,b,y,order,which,tick):
    idx=np.arange(len(y))[:,None];u=np.zeros((len(y),96,4));states=[];history=[];seen=[]
    for lesson in range(4):
        cur=np.arange(4*lesson,4*lesson+4);history.append([])
        for step in range(24):
            if step%4==0:tick()
            cols=np.broadcast_to(cur,(len(y),4)) if which=='recent' else order[lesson,step]
            xx=x[idx,cols];bias=b[idx,cols];truth=np.eye(4)[y[idx,cols]];seen.append(cols.copy());mask=np.ones((1,96,1))
            if which=='slow' or (which=='split' and step%2):mask[:,:64]=0
            if which=='fast':mask[:,64:]=0
            pred=bias+xx@(u*mask);err=pred-(pred*truth).sum(2,keepdims=True)+.75
            delta=np.maximum(err,0)*(1-truth);delta-=truth*delta.sum(2,keepdims=True)
            grad=xx.transpose(0,2,1)@delta
            if which=='split' and not step%2:mask[:,64:]=0
            eta=.9/(4*np.sum(xx**2,axis=(1,2),keepdims=True)+1e-10)
            u-=eta*grad*mask
            if step%4==3:history[-1].append((b+x@u).argmax(2))
        states.append(u.copy())
    return np.array(states),np.array(history),np.array(seen)

def restore(p,net,slow,u,fac,inv):
    d=(u/fac[None,:,None])@inv;n=len(u);state=net.start(p,n);person=slow.initial(p,n)
    state['m4.F2']+=d[:,:64].astype('f')
    for j in range(2):person[f'm4.P{j}b']+=d[:,64+j*16:80+j*16].astype('f')
    return person,state
