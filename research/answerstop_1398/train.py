"""Fit evidence-dependent stopping scores from disjoint future answer checks."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,SEEDS
from learnupdate_1395.train import items,update,worlds

from itertools import combinations

MAIN = 'learn'
MODES = (MAIN,'bare','single','legacy','local','valid')
CASES = ('early','late')
PAIRS = [pair for start in (0,5) for pair in combinations(range(start,start+5),2)]


def sample(key,late):
    truth,x,l,r,y,bad = worlds(key,5)
    keep = np.random.default_rng(key+70000).integers(3,size=y.shape)!=0
    keep |= y!=bad
    initial = np.where(keep,y if late else bad,-1)[:,:5]
    return truth,x,l,r,initial,y[:,5:].reshape(16,95)


def features(table,p,x,l,r,y):
    maps = np.repeat(table[:,None],21,axis=1)
    for col,(a,b) in enumerate(PAIRS,1):
        maps[:,col,a],maps[:,col,b] = table[:,b],table[:,a]
    bi,s,j,k = np.ogrid[:16,:21,:y.shape[1],:5]
    d = x[bi,j,k,maps[bi,s,5+k]]
    fact = np.where(d,r[:,None],l[:,None])
    pred = x[bi,j,k,maps[bi,s,fact]]
    miss = ((pred!=y[:,None])&(y[:,None]>=0)).sum((2,3))
    top = p.max(-1)
    fields = [top[:,0].min(1),top[:,1].min(1),(1-top).sum((1,2)),(y>=0).sum((1,2)),miss[:,0]]
    for counts in (miss[:,1:11],miss[:,11:]):
        fields.extend((counts.min(1),(counts<=1).sum(1),(counts==2).sum(1)))
    return np.column_stack(fields)


def uncertainty(p,x,l,r):
    b = np.arange(len(p))[:,None,None]
    prob = (p[:,1,None]*x[...,5:]).sum(-1,keepdims=True)
    address = p[b,0,l]*(1-prob)+p[b,0,r]*prob
    probs = np.stack([(address*(x[...,:5]==value)).sum(-1) for value in range(4)],-1)
    assert np.allclose(probs.sum(-1),1.)
    return np.round(1-(probs*probs).sum(-1),10).reshape(len(p),-1)


def classify(p,x,l,r,y):
    table = np.c_[p[:,0].argmax(2),p[:,1].argmax(2)+5]
    i,j,k = np.indices(y.shape)
    d = x[i,j,k,table[i,k+5]]
    a = table[i,np.where(d,r,l)]
    miss = ((x[i,j,k,a]!=y)&(y>=0)).sum((1,2))
    compatible = (np.sort(table,1)==np.arange(10)).all(1)&(miss<=1)
    lower = p.max(3).min((1,2))
    return table,compatible,lower


def history(x,l,r,initial,reveal,order,theta,random):
    # Precompute all four prefixes. Stopping is applied independently to each saved prefix.
    obs = initial.copy()
    state,left,right = [v[:,:5] for v in (x,l,r)]
    available = np.ones((16,95),bool)
    batch = np.arange(16)
    log = []
    for step in range(4):
        p = update(items(state,left,right,obs),theta)
        table,compatible,lower = classify(p,state,left,right,obs)
        record = dict(features=features(table,p,state,left,right,obs).tolist(),table=table.tolist(),valid=compatible.tolist(),confidence=lower.tolist())
        log.append(record)
        if step==3:
            break
        if random:
            chosen = order[:,step]
        else:
            gains = uncertainty(p,x[:,5:],l[:,5:],r[:,5:])
            chosen = np.where(available,gains,-1).argmax(1)
        assert available[batch,chosen].all()
        available[batch,chosen] = False
        answers = reveal(chosen)
        record.update(chosen=chosen.tolist(),answers=answers.tolist())
        extra = np.full((16,1,5),-1)
        extra[batch,0,chosen%5] = answers
        obs = np.concatenate((obs,extra),axis=1)
        state,left,right = [np.concatenate((prev,allrows[batch,5+chosen//5][:,None]),axis=1)
                            for prev,allrows in ((state,x),(left,l),(right,r))]
    return log


def scenario(key,theta,late=False):
    truth,x,l,r,initial,bank = sample(key,late)
    def reveal(ids):
        nonlocal calls
        calls += 1
        return (bank[np.arange(16),ids]+int(late and calls==1))%4
    calls = 0
    log = history(x,l,r,initial,reveal,None,np.array(theta),False)
    return log,truth


def future(key,truth):
    rng = np.random.default_rng(30000000+key)
    x = rng.integers(4,size=(16,128,10))
    x[:,:,5:] %= 2
    op = rng.integers(5,10,size=(16,128))
    l = rng.integers(5,size=(16,128))
    r = (l+rng.integers(1,5,size=(16,128)))%5
    i,j = np.indices(l.shape)
    def predict(table):
        bit = x[i,j,table[i,op]]
        return x[i,j,table[i,np.where(bit,r,l)]]
    reference = predict(truth)
    return lambda table:(predict(table)==reference).all(1)


def examples(start,n,theta):
    rows,labels = [],[]
    for b in range(n):
        key = start+100*b
        log,truth = scenario(key,theta)
        check = future(key,truth)
        for rec in log:
            ok = np.array(rec['valid'])
            rows.extend(np.array(rec['features'])[ok])
            labels.extend(check(np.array(rec['table']))[ok])
    return np.array(rows),np.array(labels,dtype=float)


def design(x,model):
    u = (x[:,:len(model['mean'])]-model['mean'])/model['scale']
    return np.c_[np.ones(len(u)),u]


def fit_model(x,y):
    model = dict(mean=x.mean(0).tolist(),scale=np.maximum(x.std(0),1.e-6).tolist())
    a = design(x,model)
    w = np.zeros(a.shape[1])
    for _ in range(20):
        prob = 1/(1+np.exp(-np.clip(a@w,-40,40)))
        grad = a.T@(prob-y)+.1*w
        hess = a.T@((prob*(1-prob))[:,None]*a)+.1*np.eye(len(w))
        direction = np.linalg.solve(hess,grad)
        def objective(v):
            return np.logaddexp(0,(1-2*y)*(a@v)).sum()+.05*(v@v)
        step = 1.
        while objective(w-step*direction)>objective(w) and step>1.e-7:
            step *= .5
        w -= step*direction
    assert np.isfinite(w).all()
    model['weights'] = w.tolist()
    return model


def train():
    archive = ROOT.parent/'askbelief_1397/results'
    assert digest(archive/'fit.json')==read(archive/'records.json')['fit.json']
    theta = read(archive/'fit.json')['theta']
    x,y = examples(19800000,64,theta)
    z,t = examples(19900000,32,theta)
    models = {name:fit_model(x[:,:d],y) for name,d in [('learn',11),('bare',5)]}
    cuts = {name:float((design(z,m)@m['weights'])[t==0].max()) for name,m in models.items()}
    cuts['single'] = float(z[t==0,:2].min(1).max())
    return dict(theta=theta,models=models,cuts=cuts,train=[len(y),int(y.sum())],cal=[len(t),int(t.sum())])


def stop(record,fit):
    x = np.asarray(record['features'])
    lower = np.asarray(record['confidence'])
    valid = np.asarray(record['valid'])
    ready = {name:design(x,model)@model['weights']>fit['cuts'][name] for name,model in fit['models'].items()}
    ready.update(single=lower>fit['cuts']['single'],legacy=lower>=.995,local=np.minimum(x[:,5],x[:,8])>=2,valid=valid)
    return {k:(v&valid).tolist() for k,v in ready.items()}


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
