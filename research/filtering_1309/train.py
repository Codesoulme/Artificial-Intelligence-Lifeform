"""A recurrent binary filter trained only on histories up to length six."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from retraction_1308.train import read,save,digest,SEEDS,prior,teacher,universe,recall

MAIN='rnn'
METHODS=(MAIN,'one','trust','silent')


def train():
    return prior('fit.json')['14']


def tree(params,depth):
    w,v=params
    hidden=[np.zeros((1,12))]
    inputs=[]
    logits=[]
    for k in range(1,depth+1):
        bits=np.arange(2**k)%2
        x=np.column_stack([np.repeat(hidden[-1],2,axis=0),bits,np.ones(len(bits))])
        inputs.append(x)
        hidden.append(np.tanh(x@w))
        logits.append(hidden[-1]@v[:-1]+v[-1])
    return inputs,hidden,logits


def step(params):
    w,v=params
    inputs,h,z=tree(params,6)
    dw=np.zeros_like(w)
    dv=np.zeros_like(v)
    loss=0.
    back=np.zeros_like(h[-1])
    for k in range(6,0,-1):
        p=z[k-1]
        y=np.array([i.bit_count()<=1 for i in range(len(p))])
        loss+=np.mean(np.logaddexp(0,p)-y*p)/6
        error=(1/(1+np.exp(-p))-y)/(6*len(p))
        dv[:-1]+=h[k].T@error
        dv[-1]+=error.sum()
        delta=(error[:,None]*v[:-1]+back)*(1-h[k]**2)
        dw+=inputs[k-1].T@delta
        back=(delta@w[:12].T).reshape(-1,2,12).sum(1)
    return float(loss),[dw,dv]


def fit_model(seed):
    rng=np.random.default_rng(seed)
    params=[rng.normal(0,.2,shape) for shape in ((14,12),(13,))]
    errors=[]
    for weights,grad in zip(params,step(params)[1]):
        ix=np.unravel_index(abs(grad).argmax(),grad.shape)
        original=weights[ix]
        weights[ix]=original+1e-5
        hi=step(params)[0]
        weights[ix]=original-1e-5
        lo=step(params)[0]
        weights[ix]=original
        errors.append(float(abs((hi-lo)/2e-5-grad[ix])))
    assert max(errors)<1e-6
    avg=[np.zeros_like(w) for w in params]
    sq=[np.zeros_like(w) for w in params]
    losses=[]
    for i in range(1,1201):
        loss,grads=step(params)
        if i in (1,200,1200):
            losses.append(loss)
        for j,g in enumerate(grads):
            avg[j]=.9*avg[j]+.1*g
            sq[j]=.999*sq[j]+.001*g*g
            params[j]-=.01*avg[j]/(1-.9**i)/(np.sqrt(sq[j]/(1-.999**i))+1e-8)
    return params,dict(loss=losses,gradient=errors)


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
    print('Locked write decisions',len(result))
