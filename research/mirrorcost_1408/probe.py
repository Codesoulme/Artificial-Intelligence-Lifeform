"""Run both streams continuously without giving time, change indicator or address labels to revise."""
from pathlib import Path
import sys
import numpy as np
from train import read,save,streams,sequence,ARMS,BRANCHES,prob


def revise(state,k,x,y,fit,method):
    raw = k@state
    current = prob(raw)
    if method=='local':
        current = (1-fit['hazard'])*current+fit['hazard']/4
    hit = x[:,:4]==y[:,None]
    bit = x[:,4:]
    a = (current[:,0]*hit).sum(1,keepdims=True)
    b = (current[:,1]*hit).sum(1,keepdims=True)
    g = (current[:,2]*bit).sum(1,keepdims=True)
    likelihood = np.stack([(1-g)*hit+g*b,(1-g)*a+g*hit,(1-bit)*a+bit*b],1)
    d = fit['rate']*np.log(likelihood+fit['floor'])
    if method=='local':
        d += np.log(current)-raw
    state += k.transpose(0,2,1)@(d-d.mean(2,keepdims=True))


def predict(state,k,x):
    p = prob(k@state)
    facts = np.eye(4)[x[:,:4]]
    left,right = (p[:,:2]@facts).transpose(1,0,2)
    g = (p[:,2]*x[:,4:]).sum(1,keepdims=True)
    return (1-g)*left+g*right


def run(dest,seed,fit):
    keys = np.asarray(fit['bank'][str(seed)])
    traces = {}
    for branch in BRANCHES:
        order,before,after,_,_,_ = streams(seed,branch)
        traces[branch] = {}
        for name in ARMS:
            state = np.zeros((16,32,4))
            try:
                for idx,x,y in sequence(order,before):
                    revise(state,keys[idx],x,y,fit,name)
                preds = []
                for idx,x,y in sequence(order,after):
                    preds.append(predict(state,keys[idx],x))
                    revise(state,keys[idx],x,y,fit,name)
                probs = np.array(preds)
                assert probs.shape==(384,16,4) and np.isfinite(probs).all()
                assert abs(probs.sum(-1)-1).max()<1.e-9
                traces[branch][name] = probs.tolist()
            finally:
                state.fill(0)
            assert not state.any()
    for name in ARMS:
        assert traces['change'][name][:97]==traces['mislead'][name][:97]
    save(dest,str(seed)+'.json.gz',dict(seed=seed,traces=traces,bytes=state[0].nbytes))
    print('Saved pre-feedback predictive distributions',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,unused2,seed,unused3,fit = sys.argv[1:]
    run(Path(dest),int(seed),read(Path(fit)))
