"""Recover two independent address maps per world. No true address is passed into adapt."""
from pathlib import Path
import sys
import numpy as np
from train import worlds,items,update,read,save,SIZES,MODES
from softassign_1386.train import coupled
from softbind_1384.train import batch


def solver(x,l,r,y):
    n = l.shape[1]
    dim = 2*n
    ops = np.tile(np.arange(n,dim),len(l))
    rows = np.c_[x.reshape(-1,dim),ops,l.ravel(),r.ravel(),y.ravel()]
    task = batch(rows,np.array([0,1,0,0]))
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
    shuffled = np.stack([rng.permutation(a.ravel()).reshape(a.shape) for a in y])
    out = {}
    for name,params in [('learn',weights),('init',np.array(fit['trace'][0]['theta'])),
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


def store_and_return(selected,task):
    # Separate keys store compact address indices. No task responses are retained.
    cache = {}
    for context in (0,1):
        cache[context] = selected[context::2].astype(np.uint8,copy=True)
        if not context:
            first = answer(cache[0],tuple(v[::2] for v in task))
    replay = answer(cache[0],tuple(v[::2] for v in task))
    overwritten = answer(cache[1],tuple(v[::2] for v in task))
    return dict(table=selected.tolist(),answers=answer(selected,task).tolist(),
        before=first.tolist(),after=replay.tolist(),overwrite=overwritten.tolist(),
        pair_bytes=sum(v.nbytes for v in cache.values())//8)


def run(dest,seed,fit):
    results = {}
    for n in SIZES:
        key = 13951000+seed+n
        _,x,l,r,y,changed = worlds(key,n)
        trees = exam(key,n)
        for k in (12,24):
            for fault,obs in enumerate((y,changed)):
                selected = adapt(x[:,:k],l[:,:k],r[:,:k],obs[:,:k],fit,key+k*100)
                results[f'{n}/{k}/{fault}'] = {m:store_and_return(selected[m],trees) for m in MODES}
    save(dest,str(seed)+'.json.gz',dict(seed=seed,results=results))
    print('Recalled independent environments',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
