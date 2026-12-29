"""Vary the initial contribution of old scores without overwriting old weights."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from textkeys_1414.train import (read,save,digest,SEEDS,LEX,likelihood,
                                resolve,answers,scenario as original_scenario)
from newpairs_1415.train import render,features,support

MAIN = 'ramp'
STYLES = ('old','recent','hybrid')
METHODS = ('frozen','pairs',MAIN,'lamp','pans','abrupt','shuffle')
MODES = tuple(s+'_'+m for s in STYLES for m in METHODS)


def scenario(seed):
    return original_scenario(seed+900000)


def scale(mode,t):
    alpha = np.ones(4)
    if mode in ('ramp','shuffle','lamp','pans'):
        selected = {'lamp':[1],'pans':[2,3]}.get(mode,[0,1,2,3])
        alpha[selected] = min(1.,(t-1)/40)
    elif mode=='abrupt' and t<=40:
        alpha[:] = 0.
    return alpha


def adapt(seed,base):
    text,x,y = support(seed)
    names,idx,params = features(text,base['vocab'])
    initial = np.asarray(base['learn']['weights'])
    offset = initial.shape[1]
    start = np.pad(initial,((0,0),(0,len(params)+1)))
    other = np.random.default_rng(36010000+seed).permutation(y)
    out = dict(vocab=base['vocab'],params=params)
    for mode in METHODS:
        w = start.copy()
        mask = np.arange(w.shape[1])>offset
        if mode=='frozen':
            mask[:] = False
        labels = other if mode=='shuffle' else y
        u,v = np.zeros_like(w),np.zeros_like(w)
        losses = []
        for t in range(1,82):
            active = w.copy()
            active[:,:offset] *= scale(mode,t)[:,None]
            value,d = likelihood(names,idx,active,x,labels)
            if t in (1,21,41,61,81):
                losses.append(float(value))
            if t==81 or mode=='frozen':
                break
            d[:,~mask] = 0
            u,v = .9*u+.1*d,.999*v+.001*d*d
            w -= .10*(u/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1.e-8)
        assert np.array_equal(w[:,~mask],start[:,~mask])
        out[mode] = dict(weights=w.tolist(),loss=losses,trainable=int(4*mask.sum()))
    return out


def train():
    src = ROOT.parent/'textkeys_1414/results'
    assert digest(src/'fit.json')==read(src/'records.json')['fit.json']
    base = read(src/'fit.json')
    past = ROOT.parent/'newpairs_1415/results'
    assert digest(past/'fit.json')==read(past/'records.json')['fit.json']
    prior = read(past/'fit.json')
    fitted = dict(bank=base['bank'],hazard=.02,rate=.7,floor=.05,
                models={str(k):adapt(k,base['models'][str(k)]) for k in SEEDS})
    for seed,model in fitted['models'].items():
        for key in ('params','vocab','pairs','frozen'):
            assert model[key]==prior['models'][seed][key]
    return fitted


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
