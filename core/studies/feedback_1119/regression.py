import numpy as np
from train import project

def task():
    names='松竹兰梅柳枫杏梨风雨霜雪河溪山海';rng=np.random.default_rng(1025100)
    patterns=(('我见到了{}','刚看见{}','我找到{}了'),('听说见到{}','别人说找到{}了'),('想问{}','请查一下{}','{}在哪'),('刚找到的是{}','{}我见到了'),('别人说见到了{}','听说刚找到{}'),('查一下{}在哪','{}我想问一下'))
    chars='□东南西北'+names+''.join(sorted(set(''.join(s for group in patterns for s in group))-set('{}东南西北'+names)))+'白夜班'
    pool=[a+b for i,a in enumerate(names[:8]) for j,b in enumerate(names[8:]) if (i+j)%4!=0]
    texts=[]
    for i in range(16):
        sample=rng.choice(pool,16,replace=False);lines=[]
        for name in sample:
            prefix=rng.choice(['白班','夜班']);lines.append([[chars.index(c) for c in (prefix+pattern.format(name))] for pattern in patterns[-1]])
        texts.append(lines)
    raw=np.zeros((2,16,16,10),int)
    for i,rows in enumerate(texts):
        for j,line in enumerate(rows):
            for k,ids in enumerate(line):raw[k,i,j,:len(ids)]=ids
    return raw,rng.integers(4,size=(16,16))

def features(p,q,net,tick,scale):
    rows=[]
    for batch in np.split(q,8):
        tick();x,b,f,inv=project(p,batch,net);rows.append((x*f/scale,b))
    return np.concatenate([a for a,b in rows]),np.concatenate([b for a,b in rows]),inv

def online(x,b,y):
    batch=len(y);v=np.zeros((batch,32,4));prec=np.broadcast_to(np.eye(32)*1e4,(batch,32,32)).copy();traj=[]
    for t in range(16):
        a=x[:,t:t+1];right=np.eye(4)[y[:,t:t+1]]-b[:,t:t+1];h=prec@a.transpose(0,2,1);d=h/(1+a@h)
        v+=d@(right-a@v);prec-=d@(a@prec)
        if t%4==3:traj.append(v.copy())
    return np.stack(traj)

def direct(x,b,y):
    xt=x.transpose(0,2,1);return xt@np.linalg.solve(x@xt+1e-4*np.eye(x.shape[1]),np.eye(4)[y]-b)
