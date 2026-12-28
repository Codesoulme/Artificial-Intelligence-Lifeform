"""Forecast a new long request while preserving the outcomes of revisited edges."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from factorlearn_1358.train import (SEEDS,read,save,digest,archive,predict,tensors,local,teacher,
                                   FIXED,matrix,pool,scenes)
MAIN='trained'
SOURCES=('random','fixed')
ARMS=(MAIN,'fixed','one','local','marginal','redraw','joint','certain')


def train():
    return dict(test=6761590,lengths=list(range(12,28)),sizes=[3,5])


def fresh(size,cfg):
    rng=np.random.default_rng(cfg['test']+size)
    prior=archive('factorlearn_1358','fit.json')
    for p,_,_,_ in scenes(prior['test'],prior,size,False):
        yield p,[dict(start=int(rng.integers(2)),ops=rng.integers(size,size=n).tolist())
                 for n in cfg['lengths']]


def infer(h,params,base):
    k=h.shape[-1]
    eyes=np.eye(k)[None,:,None,:]
    return np.array([predict(params,h,eyes)[0],predict(FIXED,h,eyes)[0],
                     predict(FIXED,h,eyes,1)[0],list(map(np.mean,base))])


def reuse(q,probs):
    values=[None]*probs.shape[1]
    result=np.zeros(len(probs))
    def walk(t,x,mass):
        while t<len(q['ops']):
            j=2*q['ops'][t]+x
            t+=1
            if values[j] is None:
                for a in (0,1):
                    values[j]=a
                    walk(t,a,mass*(probs[:,j] if a else 1-probs[:,j]))
                values[j]=None
                return
            x=values[j]
        if x:
            result[:]+=mass
    walk(0,q['start'],np.ones(len(probs)))
    return result


def redraw(q,probs):
    state=float(q['start'])
    for op in q['ops']:
        a,b=probs[2*op:2*op+2]
        state=(1-state)*a+state*b
    return state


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
    print('Locked split',len(result))
