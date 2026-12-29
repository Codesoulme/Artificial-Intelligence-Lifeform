"""Rebuild only the two recent rounds when a delayed response arrives."""
from pathlib import Path
import sys
import numpy as np
from train import read,save,streams,sequence,MODES,source,review,decisions,BRANCHES,prob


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


def advance(state,keys,round_data,fit,chosen=None,reply=None,only=False,collect=False):
    answers = []
    for i,(idx,x,y) in enumerate(round_data):
        k = keys[idx]
        if collect:
            answers.append(predict(state,k,x))
        if chosen is not None:
            y = np.where(chosen==i,reply[i],y)
        if only:
            use = chosen==i
            if use.any():
                tmp = state[use]
                revise(tmp,k[use],x[use],y[use],fit,'local')
                state[use] = tmp
        else:
            revise(state,k,x,y,fit,'local')
    return answers


def simulate(initial,keys,events,when,replies,mode,fit):
    state = initial.copy()
    checkpoints,history = [],[]
    try:
        for r in range(24):
            if r>=2 and mode!='none':
                chosen,reply = when[r-2],replies[r-2]
                if mode.startswith('append'):
                    advance(state,keys,events[r-2],fit,chosen,reply,only=True)
                else:
                    state[...] = checkpoints[0]
                    advance(state,keys,events[r-2],fit,chosen,reply)
                    checkpoints[1][...] = state
                    advance(state,keys,events[r-1],fit)
            if len(checkpoints)==2:
                checkpoints.pop(0).fill(0)
            checkpoints.append(state.copy())
            history.extend(advance(state,keys,events[r],fit,collect=True))
        return np.asarray(history)
    finally:
        for item in checkpoints+[state]:
            item.fill(0)


def run(dest,seed,fit):
    keys = np.asarray(fit['bank'][str(seed)])
    ref = source(f'{seed}.json.gz')
    traces = {}
    for branch in BRANCHES:
        order,before,after,_,_,_ = streams(seed,branch)
        old = np.zeros((16,32,4))
        try:
            for idx,x,y in sequence(order,before):
                revise(old,keys[idx],x,y,fit,'local')
            events = list(sequence(order,after))
            steps = [events[j:j+16] for j in range(0,384,16)]
            schedule = np.array(fit['schedule'][str(seed)][branch]).reshape(24,16)
            truth = np.stack([case[4] for case in after],axis=-1).reshape(16,24,16).transpose(1,2,0)
            out = {}
            for method in MODES:
                feedback = review(seed,truth,method in ('noisy','append_bad'))
                scores = simulate(old,keys,steps,schedule,feedback,method,fit)
                prior = np.asarray(ref[branch]['local'])
                assert np.array_equal(scores[:32],prior[:32])
                if method=='none':
                    assert np.array_equal(scores,prior)
                out[method] = dict(pred=decisions(scores).tolist(),peak=scores.max(2).tolist())
            traces[branch] = out
        finally:
            old.fill(0)
    save(dest,str(seed)+'.json.gz',traces)
    print('Tested delayed updates and future-only predictions',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,unused2,seed,unused3,fit = sys.argv[1:]
    run(Path(dest),int(seed),read(Path(fit)))
