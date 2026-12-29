"""Run both streams continuously without giving time, change indicator or address labels to revise."""
from pathlib import Path
import sys
import numpy as np
from train import read,save,streams,sequence,MODES,CUTS,prob


def revise(state,k,x,y,fit,method):
    if method=='global':
        state *= fit['decay']
    raw = k@state
    current = prob(raw)
    if method in ('local','joint'):
        current = (1-fit['hazard'])*current+fit['hazard']/4
    hit = x[:,:4]==y[:,None]
    bit = x[:,4:]
    a = (current[:,0]*hit).sum(1,keepdims=True)
    b = (current[:,1]*hit).sum(1,keepdims=True)
    g = (current[:,2]*bit).sum(1,keepdims=True)
    likelihood = np.stack([(1-g)*hit+g*b,(1-g)*a+g*hit,(1-bit)*a+bit*b],1)
    d = fit['rate']*np.log(likelihood+fit['floor'])
    if method in ('local','joint'):
        d += np.log(current)-raw
    state += k.transpose(0,2,1)@(d-d.mean(2,keepdims=True))


def run(dest,seed,fit):
    traces = {}
    for branch in ('static','change'):
        order,initial,later,_,_,_ = streams(seed,branch=='change')
        traces[branch] = {}
        for name in MODES:
            state = np.zeros((16,32,4))
            keys = np.array(fit['bank'][str(seed)]['joint' if name=='joint' else 'shallow'])
            stages = {}
            try:
                for offset,cases in [(0,initial),(24,later)]:
                    for i,(idx,x,y) in enumerate(sequence(order,cases),1):
                        revise(state,keys[idx],x,y,fit,name)
                        t = offset+i//16
                        if i%16==0 and t in CUTS:
                            scores = keys@state
                            selected = scores[np.arange(16)[:,None,None],order]
                            assert np.isfinite(selected).all()
                            stages[str(t)] = selected.tolist()
                traces[branch][name] = stages
            finally:
                state.fill(0)
            assert not state.any()
    for name in MODES:
        assert traces['static'][name]['24']==traces['change'][name]['24']
    save(dest,str(seed)+'.json.gz',dict(seed=seed,order=order.tolist(),traces=traces,bytes=state[0].nbytes))
    print('Completed paired streams',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,unused2,seed,unused3,fit = sys.argv[1:]
    run(Path(dest),int(seed),read(Path(fit)))
