"""One event at a time. No permutation, address label or history is passed to revise()."""
from pathlib import Path
import sys
import numpy as np
from train import read,save,streams,sequence,ARMS,CUTS,prob,items,update


def revise(state,k,x,y,rate,floor):
    current = prob(k@state)
    hit = x[:,:4]==y[:,None]
    bit = x[:,4:]
    a = (current[:,0]*hit).sum(1,keepdims=True)
    b = (current[:,1]*hit).sum(1,keepdims=True)
    g = (current[:,2]*bit).sum(1,keepdims=True)
    likelihood = np.stack([(1-g)*hit+g*b,(1-g)*a+g*hit,(1-bit)*a+bit*b],1)
    d = np.log(likelihood+floor)
    state += rate*(k.transpose(0,2,1)@(d-d.mean(2,keepdims=True)))


def run(dest,seed,fit):
    order,cases = streams(seed)
    traces = {}
    for name in ARMS:
        matrix = np.zeros((16,32,4))
        keys = np.eye(32) if name=='exact' else np.array(fit['bank'][str(seed)]['shallow' if name=='shuffle' else name])
        stages = {}
        try:
            for i,(idx,x,y) in enumerate(sequence(order,cases),1):
                revise(matrix,keys[idx],x,np.roll(y,1) if name=='shuffle' else y,fit['rate'],fit['floor'])
                if i%16==0 and i//16 in CUTS:
                    scores = keys@matrix
                    selected = scores[np.arange(16)[:,None,None],order]
                    assert np.isfinite(selected).all()
                    stages[str(i//16)] = selected.tolist()
            traces[name] = stages
        finally:
            matrix.fill(0)
        assert not matrix.any()
    replay = {}
    for t in CUTS:
        batch = []
        for _,x,l,r,_,y in cases:
            support = items(x[:,:t],l[:,:t],r[:,:t],y[:,:t])
            batch.append(update(support,np.array(fit['theta'])).reshape(16,8,4))
        replay[str(t)] = np.stack(batch,1).tolist()
    save(dest,str(seed)+'.json.gz',dict(seed=seed,order=order.tolist(),traces=traces,batch=replay,bytes=matrix[0].nbytes))
    print('Completed interleaved online updates',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,unused2,seed,unused3,fit = sys.argv[1:]
    run(Path(dest),int(seed),read(Path(fit)))
