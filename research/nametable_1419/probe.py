"""Resolve mentions before allocating any of the twelve local name slots."""
from pathlib import Path
import sys
import re
import numpy as np
from train import (read,save,scenario,labels,questions,features,resolve,LEX,
                   KINDS,METHODS,CONDITIONS)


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
            valid = (roles>=0).all(1)
            room,lamp,left,right = np.maximum(roles,0).T
            index = order[np.arange(16),room]
            loc = np.take_along_axis(index,np.column_stack((left,right,4+lamp)),1)
            revise(state,keys[loc]*valid[:,None,None],obs,reply,fit,'local')
        scores = keys@state
        return scores[np.arange(16)[:,None,None],order].tolist()
    finally:
        state.fill(0)


def mentions(sentence):
    groups = [[],[],[]]
    def token(match):
        string,kind = match.groups()
        j = '馆灯盘'.index(kind)
        local = len(groups[j])
        groups[j].append(string)
        return LEX[1][j][local]+kind
    masked = re.sub(r'「([^」]+)」([馆灯盘])',token,sentence)
    assert list(map(len,groups))==[2,2,3]
    return groups,masked


def allocate(candidates,chosen,method,initial=None):
    tables = [[group.copy() for group in row] for row in initial] if initial is not None else [[[],[],[]] for _ in range(16)]
    slots = []
    for n,(groups,pick) in enumerate(zip(candidates,chosen,strict=True)):
        registry = tables[n%16]
        current = [groups[j][k] for j,k in zip(KINDS,pick)]
        if n<6144:
            if method=='all':
                arrivals = [(j,key) for j,items in enumerate(groups) for key in items]
            else:
                arrivals = zip(KINDS,current)
            for j,key in arrivals:
                if len(registry[j])<4 and key not in registry[j]:
                    registry[j].append(key)
        row = [registry[j].index(key) if key in registry[j] else -1 for j,key in zip(KINDS,current)]
        if n>=6144 and method=='rotate':
            row = [(s+1)%4 if s>=0 else s for s in row]
        slots.append(row)
    return tables,np.array(slots).reshape(-1,16,4)


def run(dest,seed,fit):
    model = fit['models'][str(seed)]
    order,_,roles,obs,feedback,_ = scenario(seed)
    keys = np.asarray(fit['bank'][str(seed)])
    out = dict(structured=teach(order,keys,obs,feedback,roles[:384],fit))
    code = labels(seed)
    for condition in CONDITIONS:
        texts = questions(seed,roles,code,condition)
        candidates,masked = zip(*(mentions(s) for s in texts))
        names,indices,_ = features(masked,model['lookup'])
        out[condition] = dict(examples=texts[::512])
        for policy in ('shared','shuffle'):
            positions = resolve(names,indices[1],np.asarray(model[policy]['weights']))
            out[condition][policy] = positions.tolist()
            for method in METHODS:
                if (method=='shuffle')!=(policy=='shuffle'):
                    continue
                initial = [[v[:4] for v in row] for row in code] if method=='known' else None
                registry,slots = allocate(candidates,positions,method,initial)
                scores = teach(order,keys,obs,feedback,slots[:384],fit)
                out[condition+'_'+method] = dict(tables=registry,slots=slots.tolist(),scores=scores)
    save(dest,str(seed)+'.json.gz',out)
    print('Finished paired question pathways',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,unused1,unused2,seed,unused3,fit = sys.argv[1:]
    run(Path(dest),int(seed),read(Path(fit)))
