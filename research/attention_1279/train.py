"""A trainable scalar attention gate over two marked clauses."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest

MAIN=('base','extended')
TASKS=('normal','reverse')
METHODS=('gate','order','mean','hard')
STEPS=500


def phrases(delta):
    banks=[]
    for y in range(3):
        when=['上次','上回','最近一次'] if y==0 else ['此刻','现在','当前']
        verb=['估计','推断','推测'] if y==1 else ['确认','查实','核实']
        noun=['去向','方向','方位']
        banks.append([when[i]+verb[j]+'的'+noun[(2*i+2*j+delta)%3]
                      for i in range(3) for j in range(3)])
    return banks


def quartet(a,b,x,y,verb):
    for u,v,left,right in [(a,b,x,y),(b,a,y,x)]:
        p,q='请'+verb+left,'勿'+verb+right
        for first,second in [(p,q),(q,p)]:
            yield dict(text=first+'，'+second+'。',normal=u,reverse=v)


def teaching():
    sup=read(ROOT.parent/'mandarin_1278/support.json.gz')
    old=[{k:r[k] for k in ('text',*TASKS)} for r in sup['items']]
    rows=old.copy()
    bank=phrases(1)
    for a,b in [(0,1),(0,2),(1,2)]:
        for i in range(9):
            rows.extend(quartet(a,b,bank[a][i],bank[b][(i+1)%9],'讲'))
    return dict(base=old,extended=rows),sup['distinct']


def features(texts,alphabet):
    n=len(texts)
    x=np.zeros((n,2,len(alphabet)+1))
    m=np.empty((n,2),int)
    for i,t in enumerate(texts):
        segments=t[:-1].split('，')
        assert len(segments)==2
        for k,s in enumerate(segments):
            m[i,k]=alphabet.index(s[0])
            for c in s[1:]:
                if c in alphabet:
                    x[i,k,alphabet.index(c)]+=1
            x[i,k,-1]=1
    return x,m


def softmax(x):
    z=np.exp(x-x.max(axis=1,keepdims=True))
    return z/z.sum(axis=1,keepdims=True)


def design(x,m,g,method):
    if method=='order':
        marks=np.eye(len(g))[m]
        return np.concatenate([x,marks],axis=2).reshape(len(m),-1),None
    a=softmax(g[m])
    return (a[:,:,None]*x).sum(axis=1),a


def objective(x,m,y,w,g,method):
    z,a=design(x,m,g,method)
    p=softmax(z@w)
    loss=-np.log(p[np.arange(len(y)),y]).mean()
    error=(p-np.eye(3)[y])/len(y)
    dg=np.zeros_like(g)
    if method=='gate':
        delta=((x-z[:,None,:])*(error@w.T)[:,None,:]).sum(axis=2)
        np.add.at(dg,m,a*delta)
    return float(loss),z.T@error,dg


def optimize(x,m,y,method,marker=None):
    g=np.zeros(x.shape[2]-1)
    if marker is not None:
        g[marker]=1000
    w=np.zeros((design(x,m,g,method)[0].shape[1],3))
    history=[]
    for step in range(STEPS+1):
        loss,dw,dg=objective(x,m,y,w,g,method)
        if step in (0,1,10,100,STEPS):
            history.append(loss)
        if step<STEPS:
            w-=0.18*dw
            g-=0.8*dg
    return dict(w=w.tolist(),g=g.tolist(),loss=history,marker=marker)


def fit(texts,addresses,replies):
    y=np.array([v.index(r) for v,r in zip(addresses,replies,strict=True)])
    alphabet=sorted(set(''.join(texts))-set('，。'))
    x,m=features(texts,alphabet)
    models={name:optimize(x,m,y,name) for name in METHODS[:-1]}
    hard=[optimize(x,m,y,'hard',int(j)) for j in np.unique(m)]
    models['hard']=min(hard,key=lambda h:h['loss'][-1])
    return dict(alphabet=alphabet,models=models,hardLoss=[h['loss'][-1] for h in hard])


def train():
    src,lookup=teaching()
    result={}
    for level,rows in src.items():
        addr=[lookup[i%4] for i in range(len(rows))]
        for task in TASKS:
            answers=[a[r[task]] for a,r in zip(addr,rows,strict=True)]
            result[level+'/'+task]=fit([r['text'] for r in rows],addr,answers)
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
    print('Locked attention and baseline models',len(result))
