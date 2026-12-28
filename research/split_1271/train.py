"""Frozen evidence, separate binary supervision from previous answer demonstrations."""
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import features,labels,forward,archive,save,read,digest

MAIN=('soft1','soft2','hard1','hard2')
MODES=('full','count','square','random')


def evidence(batch,w,hard):
    logits,(_,_,gate,p,x)=forward(w,batch,'joint')
    if hard:
        x=np.einsum('ij,ijk->ik',(gate>.5).astype(float),np.eye(4)[p.argmax(2)])
    rank=w[19]*x+w[20]*x*x
    design=np.column_stack((np.ones(len(x)),x.sum(1),(x*x).sum(1)))
    return design,rank.argmax(1),logits.argmax(1)-1


def stats(x,y,w):
    z=x@w
    p=1/(1+np.exp(-z))
    loss=np.logaddexp(0.,(1-2*y)*z).mean()+.00005*(w@w)
    g=x.T@(p-y)/len(y)+.0001*w
    h=(x.T*(p*(1-p)))@x/len(y)+.0001*np.eye(3)
    return float(loss),g,h


def fit(x,y,top,mode):
    x=x.copy()
    target=(y>0).astype(float)
    if mode=='count':
        x[:,2]=0
    elif mode=='square':
        x[:,1]=0
    elif mode=='random':
        target=np.random.default_rng(127101).permutation(target)
    w=np.zeros(3)
    curve=[]
    for i in range(25):
        loss,g,h=stats(x,target,w)
        curve.append(loss)
        if i<24:
            w-=np.linalg.solve(h,g)
    assert np.isfinite(w).all() and abs(g).max()<1e-8
    ans=x@w>0
    return dict(coef=w.tolist(),loss=curve,gradient=g.tolist(),
                miss=int((~ans&(y>0)).sum()),wrong=int((ans&(top+1!=y)).sum()))


def train():
    keys,batch=features(True)
    y=labels(True,keys)
    frozen=archive('reader_1269','fit.json')['models']
    result={}
    for m in MAIN:
        w=np.array(frozen['joint'+m[-1]]['weights'])
        x,top,_=evidence(batch,w,m.startswith('hard'))
        result[m]={mode:fit(x,y,top,mode) for mode in MODES}
    return result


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
    print('Recalibrated on 1152 old examples',[(k,v['full']['miss'],v['full']['wrong']) for k,v in result.items()])
