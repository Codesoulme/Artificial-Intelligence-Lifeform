"""Recover two independent address maps per world. No true address is passed into adapt."""
from pathlib import Path
import sys
import numpy as np
from train import items,update,read,save,MODES,sample,LIMITS
from softassign_1386.train import coupled
from softbind_1384.train import batch


def solver(x,l,r,y):
    n = l.shape[1]
    dim = 2*n
    ops = np.tile(np.arange(n,dim),len(l))
    rows = np.c_[x.reshape(-1,dim),ops,l.ravel(),r.ravel(),y.ravel()]
    task = batch(rows[rows[:,-1]>=0],np.array([0,1,0,0]))
    score = np.zeros((dim,dim))
    mask = np.equal.outer(np.arange(dim)//n,np.arange(dim)//n)
    m,v = score.copy(),score.copy()
    for step in range(1,81):
        grad = coupled(score,mask,task,6)[1]
        m,v = .9*m+.1*grad,.999*v+.001*grad**2
        score -= .18*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1.e-8)
    return coupled(score,mask,task,6)[2].argmax(1)


def adapt(x,l,r,y,fit,seed):
    n = l.shape[2]
    task = items(x,l,r,y)
    weights = np.asarray(fit['theta'])
    rng = np.random.default_rng(seed)
    shuffled = y.copy()
    for a in shuffled:
        a[a>=0] = rng.permutation(a[a>=0])
    out = {}
    for name,params in [('learn',weights),('init',np.array(fit['init'])),
                        ('fixed',np.array([0.,0.,-9.,-9.])),('shuffle',weights)]:
        p = update(items(x,l,r,shuffled) if name=='shuffle' else task,params)
        assert np.isfinite(p).all()
        out[name] = np.c_[p[:,0].argmax(-1),p[:,1].argmax(-1)+n]
    out['adam'] = np.stack([solver(*z) for z in zip(x,l,r,y,strict=True)])
    return out


def exam(seed,n):
    rng = np.random.default_rng(seed+50000)
    x = rng.integers(4,size=(16,32,2*n))
    x[:,:,n:] %= 2
    other = x.copy()
    other[np.arange(16)[:,None],np.arange(32),rng.integers(n,2*n,size=(16,32))] ^= 1
    nodes = rng.integers(n,2*n,size=(16,32,127))
    leaves = rng.integers(n,size=(16,32,128))
    return tuple(np.concatenate(pair,axis=1) for pair in [(x,other),(nodes,nodes),(leaves,leaves)])


def answer(table,task):
    x,nodes,leaves = task
    p = np.zeros(x.shape[:2],int)
    i,j = np.indices(p.shape)
    values = np.take_along_axis(x,table[:,None,:],2)
    for _ in range(7):
        p = p*2+1+values[i,j,nodes[i,j,p]]
    return values[i,j,leaves[i,j,p-127]]


def run(dest,seed,fit):
    result = {}
    for b in range(4):
        key,_,x,l,r,labels = sample(seed,b)
        task = exam(key,5)
        for k in LIMITS:
            tables = adapt(x[:,:k],l[:,:k],r[:,:k],labels[:,:k],fit,key+80000+k)
            result[f'{b}/{k}'] = {m:dict(table=tables[m].tolist(),answers=answer(tables[m],task).tolist()) for m in MODES}
    save(dest,str(seed)+'.json.gz',dict(seed=seed,results=result))
    print('Tested sparse tasks',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
