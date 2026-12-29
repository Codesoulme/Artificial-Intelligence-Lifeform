"""Train fresh role selectors under crossed data and distance conditions."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from textkeys_1414.train import (read,save,digest,SEEDS,LEX,parse,likelihood,
                                resolve,answers,scenario as original_scenario)
from negcross_1417.train import render

MAIN = 'shared'
STYLES = ('read0','read1','look0','look1','long0','long1')
METHODS = (MAIN,'fixed','tiedshared','tiedfixed','shuffle')
MODES = tuple(s+'_'+m for s in STYLES for m in METHODS)


def scenario(seed):
    return original_scenario(seed+1800000)


def terms(window):
    result = []
    # Keep only the candidate's local clause and never cross another name.
    for sign,part in [('-',window[:6][::-1]),('+',window[6:])]:
        for j,c in enumerate(part):
            if c in '◇□。，':
                break
            key = sign+str(j)
            result.append(key+c)
            if j:
                result.append(key+(c+part[j-1] if sign=='-' else part[j-1]+c))
    return result


def features(texts,lookup=None):
    rows = [parse(q,LEX[1]) for q in texts]
    observed = [[terms(w) for w in windows] for _,windows in rows]
    if lookup is None:
        lookup = sorted({token for row in observed for seq in row for token in seq})
    fixed = {key:i+1 for i,key in enumerate(lookup)}
    shared = {key:i+1 for i,key in enumerate(sorted({s[0]+s[2:] for s in lookup}))}
    ids = np.zeros((2,len(rows),7,18),dtype=np.int32)
    for i,group in enumerate(observed):
        for j,seq in enumerate(group):
            ids[0,i,j,:len(seq)] = [fixed.get(k,0) for k in seq]
            ids[1,i,j,:len(seq)] = [shared.get(k[0]+k[2:],0) for k in seq]
    return np.array([n for n,_ in rows]),ids,lookup


def samples(seed):
    rng = np.random.default_rng(39000000+seed)
    conditions = rng.permutation(np.arange(128)%4)
    texts,scenes,labels = [[],[]],[],[]
    for code in conditions:
        j,k = rng.integers(4,size=2)
        a,b = rng.permutation(4)[:2]
        obs = rng.integers(4,size=(4,8))
        obs[:,4:] %= 2
        scenes.append(obs)
        labels.append(int(obs[j,b if obs[j,k+4] else a]))
        order = int(rng.integers(2**31))
        for pool,variant in zip(texts,[code,3*(code%2)]):
            pool.append(render(np.random.default_rng(order),(j,k,a,b),STYLES[variant]))
    return texts,np.array(scenes),np.array(labels)


def fit(seed):
    texts,x,y = samples(seed)
    names,indices,lookup = features(texts[0]+texts[1])
    assert np.array_equal(names[:128],names[128:])
    out = dict(lookup=lookup)
    shuffled = np.random.default_rng(39010000+seed).permutation(y)
    for method in METHODS:
        tied = method.startswith('tied')
        share = not method.endswith('fixed')
        idx = indices[int(share),128*int(tied):128*(int(tied)+1)]
        target = shuffled if method=='shuffle' else y
        w = np.zeros((4,1+int(indices[int(share)].max())))
        m,v = np.zeros_like(w),np.zeros_like(w)
        losses = []
        for step in range(1,81):
            loss,d = likelihood(names[:128],idx,w,x,target)
            if step==1:
                losses.append(loss)
            d[:,0] = 0
            m,v = .9*m+.1*d,.999*v+.001*d*d
            w -= .1*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1.e-8)
        losses.append(likelihood(names[:128],idx,w,x,target)[0])
        out[method] = dict(weights=w.tolist(),loss=losses)
    return out


def train():
    src = ROOT.parent/'negcross_1417/results'
    assert digest(src/'fit.json')==read(src/'records.json')['fit.json']
    bank = read(src/'fit.json')['bank']
    return dict(bank=bank,hazard=.02,rate=.7,floor=.05,models={str(k):fit(k) for k in SEEDS})


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked instructions',len(result))
