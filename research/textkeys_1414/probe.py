"""Every language-selected role changes which keys receive feedback or are read later."""
from pathlib import Path
import sys
import numpy as np
from train import read,save,scenario,render,LEX,encode,resolve,MODES


def prob(v):
    a = np.exp(v-v.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)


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


def teach(order,keys,x,y,selected,fit):
    state = np.zeros((16,32,4))
    try:
        for roles,obs,reply in zip(selected,x,y,strict=True):
            room,lamp,left,right = roles.T
            index = order[np.arange(16),room]
            loc = np.take_along_axis(index,np.column_stack((left,right,4+lamp)),1)
            revise(state,keys[loc],obs,reply,fit,'local')
        scores = keys@state
        return scores[np.arange(16)[:,None,None],order].tolist()
    finally:
        state.fill(0)


def run(dest,seed,fit):
    model = fit['models'][str(seed)]
    order,_,roles,obs,feedback,_ = scenario(seed)
    keys = np.asarray(fit['bank'][str(seed)])
    out = dict(structured=teach(order,keys,obs,feedback,roles[:384],fit))
    for k,style in enumerate(('seen','mixed','new')):
        rng = np.random.default_rng(34040000+seed+100*k)
        texts = [render(rng,row,style) for row in roles.reshape(-1,4)]
        names,idx,_ = encode(texts,LEX[int(style!='seen')],model['vocab'])
        controls = {'seen':[], 'mixed':['shuffle','first'], 'new':['new_shuffle','new_first']}
        for mode in [style]+controls[style]:
            w = np.asarray(model['shuffle' if mode.endswith('shuffle') else 'learn']['weights'])
            if mode.endswith('first'):
                w = np.zeros_like(w)
            picked = resolve(names,idx,w).reshape(roles.shape)
            out[mode] = dict(roles=picked.tolist(),scores=teach(order,keys,obs,feedback,picked[:384],fit),
                             examples=texts[::512])
    save(dest,str(seed)+'.json.gz',out)
    print('Finished paired question pathways',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,unused2,seed,unused3,fit = sys.argv[1:]
    run(Path(dest),int(seed),read(Path(fit)))
