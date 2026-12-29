"""Apply frozen verification decisions using only reviews delivered before each new round."""
from pathlib import Path
import sys
import numpy as np
from train import read,save,blocks,risks,streams,sequence,ARMS,MODES,conflicts,review,decisions,BRANCHES,prob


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


def choose(fast,slow,history,model):
    risk = risks(fast,slow,history,np.array(model['w']))
    u = blocks(1-fast.max(2))
    def first(scores,levels,price):
        flags = (scores>=levels)&(scores>price)
        return np.where(flags.any(1),flags.argmax(1),-1).tolist()
    return dict(optional=first(risk,model['risk'],.25),force=first(risk,model['risk'],-1),
                low=first(u,model['uncertain'],.05),
                first=first(blocks((fast.max(2)<.8).astype(float)),1,0))


def advance(state,keys,round_data,fit,chosen=None,reply=None,collect=False):
    answers = []
    for i,(idx,x,y) in enumerate(round_data):
        k = keys[idx]
        if collect:
            answers.append(predict(state,k,x))
        if chosen is not None:
            y = np.where(chosen==i,reply[i],y)
        revise(state,k,x,y,fit,'local')
    return np.asarray(answers)


def simulate(initial,keys,events,when,replies,mode,fit,levels):
    state = initial.copy()
    checkpoints,history,weights = [],[],[]
    try:
        for r in range(24):
            if r>=2 and mode!='none':
                left = checkpoints[1].copy()
                right = checkpoints[0].copy()
                advance(right,keys,events[r-2],fit,when[r-2],replies[r-2])
                if mode=='context' or mode=='shift':
                    w = np.where(levels[r-2]<0,0,np.asarray(fit['policy'])[levels[r-2]])
                else:
                    w = np.full(16,1. if mode=='hard' else fit['pooled'])
                weights.append(w.tolist())
                state[...] = left+w[:,None,None]*(right-left)
                if mode=='hard':
                    state[...] = right
                checkpoints[1][...] = state
                advance(state,keys,events[r-1],fit)
                left.fill(0)
                right.fill(0)
            if len(checkpoints)==2:
                checkpoints.pop(0).fill(0)
            checkpoints.append(state.copy())
            history.extend(advance(state,keys,events[r],fit,collect=True))
        return np.asarray(history),weights
    finally:
        for item in checkpoints+[state]:
            item.fill(0)


def run(dest,seed,fit):
    keys = np.asarray(fit['bank'][str(seed)])
    traces = {}
    for branch in BRANCHES:
        order,before,after,_,_,_ = streams(seed+2000000,branch)
        traces[branch] = {}
        for name in ARMS:
            state = np.zeros((16,32,4))
            try:
                for idx,x,y in sequence(order,before):
                    revise(state,keys[idx],x,y,fit,name)
                if name=='local':
                    initial = state.copy()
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
        fast,slow = [np.array(traces[branch][n]) for n in ARMS]
        recent = np.zeros((4,16,2))
        history = []
        for i,(_,_,y) in enumerate(sequence(order,after)):
            j = i%4
            history.append(recent[j].copy())
            surprise = np.stack([1-a[i,np.arange(16),y] for a in (fast,slow)],1)
            recent[j] = .75*recent[j]+.25*surprise
        setting = choose(fast,slow,np.array(history),fit['rule'][str(seed)])['optional']
        when = np.asarray(setting).reshape(24,16)
        truth,ordinary = [np.stack([case[i] for case in after],axis=-1).reshape(16,24,16).transpose(1,2,0) for i in (4,5)]
        noisy = review(seed+2000000,truth,True)
        data = list(sequence(order,after))
        steps = [data[t:t+16] for t in range(0,384,16)]
        out = dict(schedule=setting)
        try:
            for mode in MODES:
                levels = conflicts(when,ordinary,noisy,mode=='shift')
                scores,weights = simulate(initial,keys,steps,when,noisy,mode,fit,levels)
                assert np.array_equal(scores[:32],fast[:32])
                if mode=='none':
                    assert np.array_equal(scores,fast)
                out[mode] = dict(pred=decisions(scores).tolist(),peak=scores.max(2).tolist(),weights=weights)
        finally:
            initial.fill(0)
        traces[branch] = out
    for n in (4,10,16):
        assert traces['change']['schedule'][:16*n]==traces['noise'+str(n)]['schedule'][:16*n]
    save(dest,str(seed)+'.json.gz',traces)
    print('Applied delayed verification with frozen trust estimates',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,unused2,seed,unused3,fit = sys.argv[1:]
    run(Path(dest),int(seed),read(Path(fit)))
