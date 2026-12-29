"""Fit a residual for unfamiliar characters and adjacent pairs, using final answers only."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from textkeys_1414.train import (read,save,digest,SEEDS,LEX,ROOM,LAMP,PANS,parse,likelihood,
                                resolve,answers,distractor,scenario as original_scenario)

MAIN = 'pairs'
STYLES = ('old','recent','hybrid')
METHODS = ('frozen','chars',MAIN,'shuffle','full','cold')
MODES = tuple(s+'_'+m for s in STYLES for m in METHODS)


def scenario(seed):
    return original_scenario(seed+500000)


def render(rng,roles,kind):
    room,lamp,off,on = map(int,roles)
    assert off!=on
    rx,lx,px = LEX[1]
    styles = rng.integers(2,size=3)
    if kind=='recent':
        styles[:] = 2
    elif kind=='hybrid':
        styles[rng.permutation(3)[:rng.integers(1,3)]] = 2
    else:
        assert kind=='old'
    place = ROOM[styles[0]].format(rx[room],rx[distractor(rng,{room})])
    light = LAMP[styles[1]].format(lx[lamp],lx[distractor(rng,{lamp})])
    options = (off,on,distractor(rng,{off,on}))
    pans = [s.format(px[v]) for s,v in zip(PANS[styles[2]],options)]
    rng.shuffle(pans)
    intro = [place,light]
    rng.shuffle(intro)
    return '。'.join(intro+['，'.join(pans)])+'。'


def extra(chars,known):
    # A residual may fire only where at least one input character is new.
    terms = [str(k)+':'+c for k,c in enumerate(chars) if c not in known]
    terms += [str(k)+':'+a+b for k,(a,b) in enumerate(zip(chars,chars[1:]))
              if k!=5 and (a not in known or b not in known)]
    return terms


def features(texts,vocab,params=None):
    examples = [parse(q,LEX[1]) for q in texts]
    known = {c:i+1 for i,c in enumerate(vocab)}
    if params is None:
        params = sorted({s for _,group in examples for chars in group for s in extra(chars,known)})
    offset = 10*(len(vocab)+1)
    layout = {c:offset+1+k for k,c in enumerate(params)}
    x = np.full((len(texts),7,28),offset,dtype=np.int32)
    for i,(_,windows) in enumerate(examples):
        for slot,chars in enumerate(windows):
            ids = [k*(len(vocab)+1)+known.get(c,0) for k,c in enumerate(chars)]
            ids.extend(layout[s] for s in extra(chars,known) if s in layout)
            x[i,slot,:len(ids)] = ids
    return np.array([labels for labels,_ in examples]),x,params


def support(seed):
    rng = np.random.default_rng(36000000+seed)
    texts,obs,labels = [],[],[]
    for _ in range(128):
        j,k = rng.integers(4,size=2)
        a,b = rng.permutation(4)[:2]
        x = rng.integers(4,size=(4,8))
        x[:,4:] %= 2
        labels.append(int(x[j,b if x[j,4+k] else a]))
        texts.append(render(rng,(j,k,a,b),'recent'))
        obs.append(x)
    return texts,np.array(obs),np.array(labels)


def adapt(seed,base):
    text,x,y = support(seed)
    names,idx,params = features(text,base['vocab'])
    initial = np.asarray(base['learn']['weights'])
    offset = initial.shape[1]
    start = np.pad(initial,((0,0),(0,len(params)+1)))
    other = np.random.default_rng(36010000+seed).permutation(y)
    out = dict(vocab=base['vocab'],params=params)
    for mode in METHODS:
        w = np.zeros_like(start) if mode=='cold' else start.copy()
        mask = np.ones(w.shape[1],dtype=bool)
        mask[offset] = False
        if mode not in ('full','cold'):
            mask[:offset] = False
        if mode=='chars':
            mask[offset+1:] = [len(k.split(':',1)[1])==1 for k in params]
        if mode=='frozen':
            mask[:] = False
        labels = other if mode=='shuffle' else y
        u,v = np.zeros_like(w),np.zeros_like(w)
        losses = []
        for t in range(1,82):
            value,d = likelihood(names,idx,w,x,labels)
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
    return dict(bank=base['bank'],hazard=.02,rate=.7,floor=.05,
                models={str(k):adapt(k,base['models'][str(k)]) for k in SEEDS})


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
