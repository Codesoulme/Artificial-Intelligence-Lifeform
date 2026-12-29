"""Reveal one response after each query, keeping the test layout outside the planner."""
from pathlib import Path
import sys
import numpy as np
from train import items,update,read,save,MODES,sample


def uncertainty(p,x,l,r):
    b = np.arange(len(p))[:,None,None]
    prob = (p[:,1,None]*x[...,5:]).sum(-1,keepdims=True)
    address = p[b,0,l]*(1-prob)+p[b,0,r]*prob
    probs = np.stack([(address*(x[...,:5]==value)).sum(-1) for value in range(4)],-1)
    assert np.allclose(probs.sum(-1),1.)
    return np.round(1-(probs*probs).sum(-1),10).reshape(len(p),-1)


def classify(p,x,l,r,y):
    table = np.c_[p[:,0].argmax(2),p[:,1].argmax(2)+5]
    i,j,k = np.indices(y.shape)
    d = x[i,j,k,table[i,k+5]]
    a = table[i,np.where(d,r,l)]
    miss = ((x[i,j,k,a]!=y)&(y>=0)).sum((1,2))
    compatible = (np.sort(table,1)==np.arange(10)).all(1)&(miss<=1)
    lower = p.max(3).min((1,2))
    return table,compatible,lower


def history(x,l,r,initial,reveal,order,theta,random):
    # Precompute all four prefixes. Stopping is applied independently to each saved prefix.
    obs = initial.copy()
    state,left,right = [v[:,:5] for v in (x,l,r)]
    available = np.ones((16,95),bool)
    batch = np.arange(16)
    log = []
    for step in range(4):
        p = update(items(state,left,right,obs),theta)
        table,compatible,lower = classify(p,state,left,right,obs)
        record = dict(table=table.tolist(),valid=compatible.tolist(),confidence=lower.tolist())
        log.append(record)
        if step==3:
            break
        if random:
            chosen = order[:,step]
        else:
            gains = uncertainty(p,x[:,5:],l[:,5:],r[:,5:])
            chosen = np.where(available,gains,-1).argmax(1)
        assert available[batch,chosen].all()
        available[batch,chosen] = False
        answers = reveal(chosen)
        record.update(chosen=chosen.tolist(),answers=answers.tolist())
        extra = np.full((16,1,5),-1)
        extra[batch,0,chosen%5] = answers
        obs = np.concatenate((obs,extra),axis=1)
        state,left,right = [np.concatenate((prev,allrows[batch,5+chosen//5][:,None]),axis=1)
                            for prev,allrows in ((state,x),(left,l),(right,r))]
    return log


def run(dest,seed,fit):
    result = []
    for b in range(8):
        x,l,r,initial,bank,order,_ = sample(seed,b)
        def reveal(ids):
            return bank[np.arange(16),ids]
        records = {}
        for mode in MODES:
            theta = np.array(fit['theta'] if mode=='learn' else [0.,0.,-9.,-9.])
            records[mode] = {name:history(x,l,r,initial,reveal,order,theta,name=='random')
                             for name in ('active','random')}
        result.append(records)
    save(dest,str(seed)+'.json.gz',dict(seed=seed,results=result))
    print('Checked inquiry prefixes',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    destination, _, _, number, _, config = sys.argv[1:]
    run(Path(destination),int(number),read(Path(config)))
