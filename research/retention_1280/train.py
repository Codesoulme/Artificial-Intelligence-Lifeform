"""Adapt a frozen T1279 content readout, retaining previous gate differences."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest
from attention_1279.train import teaching

MAIN='project'
METHODS=('project','direct','replay','single')
TASKS=('normal','reverse')
PARENT=ROOT.parent/'attention_1279/results'


def parent(name):
    assert digest(PARENT/name)==read(PARENT/'records.json')[name]
    return read(PARENT/name)


def rewrite(r,style):
    pieces=[]
    for s in r['text'][:-1].split('，'):
        left=s[0]=='请'
        body=s[2:] if s[1]=='讲' else s[3:]
        action={'A':('要讲','别讲'),'B':('别略过','要略过'),
                'mixA':('要讲','要略过'),'mixB':('别略过','别讲'),
                'synA':('要说','别说'),'synB':('别跳过','要跳过')}[style.removesuffix('Tail')][int(not left)]
        pieces.append('关于'+body+action if style.endswith('Tail') else '这项'+action+body)
    return dict(text='，'.join(pieces)+'。',normal=r['normal'],reverse=r['reverse'])


def stream():
    old,addresses=teaching()
    rows=old['extended']
    return {'old':rows,**{k:[rewrite(r,k) for r in rows[28:]] for k in 'AB'}},addresses


def grams(s,pairs):
    yield from s
    if pairs:
        for i in range(len(s)-1):
            yield s[i:i+2]


def encode(texts,vocab,source,pairs=True,first=False):
    alpha=source['alphabet']
    spec=source['models']['gate']
    loc={v:j for j,v in enumerate(vocab)}
    delta=np.zeros((len(texts),len(vocab)))
    bags=np.zeros((len(texts),2,len(alpha)+1))
    bags[:,:,-1]=1
    for i,t in enumerate(texts):
        for k,s in enumerate(t[:-1].split('，')):
            for token in grams(s[:1] if first else s,pairs):
                if token in loc:
                    delta[i,loc[token]]+=1-2*k
            for c in s[1:]:
                if c in alpha:
                    bags[i,k,alpha.index(c)]+=1
    return delta,bags@np.asarray(spec['w'])


def basis(d):
    _,s,v=np.linalg.svd(d,full_matrices=False)
    return v[s>s[0]*1e-10]


def forward(d,z,w):
    a=1/(1+np.exp(-(d@w)))
    return z[:,1]+a[:,None]*(z[:,0]-z[:,1]),a


def objective(d,z,w,y):
    logits,a=forward(d,z,w)
    p=np.exp(logits-logits.max(axis=1,keepdims=True))
    p/=p.sum(axis=1,keepdims=True)
    loss=-np.log(p[np.arange(len(p)),y]).mean()
    slope=((p-np.eye(3)[y])*(z[:,0]-z[:,1])).sum(axis=1)
    return float(loss),d.T@(slope*a*(1-a))/len(p)


def pack(rows,addresses,task):
    return [(r['text'],addresses[i%4],addresses[i%4][r[task]]) for i,r in enumerate(rows)]


def adapt(source,initial,stages,method):
    pairs=method!='single'
    project=method=='project'
    replay=method in ('single','replay')
    vocab=list(source['alphabet'])
    w=np.array(source['models']['gate']['g'])
    states=[]
    memory=[]
    q=np.empty((0,len(vocab)))
    for step,batch in enumerate([initial,*stages]):
        seen={v for t,_,_ in batch for s in t[:-1].split('，') for v in grams(s,pairs)}
        extra=sorted(seen-set(vocab))
        vocab.extend(extra)
        w=np.pad(w,(0,len(extra)))
        q=np.pad(q,((0,0),(0,len(extra))))
        if replay:
            memory.extend(batch)
        rows=memory if replay else batch
        d,z=encode([t for t,_,_ in rows],vocab,source,pairs)
        y=np.array([addr.index(reply) for _,addr,reply in rows])
        history=[]
        before=w.copy()
        if step:
            for i in range(201):
                loss,grad=objective(d,z,w,y)
                if i%50==0:
                    history.append(loss)
                if i<200:
                    if project:
                        grad-=q.T@(q@grad)
                    w-=0.8*grad
        drift=float(np.max(np.abs(q@(w-before)),initial=0))
        if project:
            q=basis(np.vstack((q,d)))
        states.append(dict(vocab=vocab.copy(),w=w.tolist(),basis=q.tolist(),
                           updates=len(rows)*200 if step else 0,loss=history,drift=drift))
    return states


def train():
    models=parent('fit.json')
    data,addr=stream()
    result={}
    for task in TASKS:
        source=models['extended/'+task]
        old=pack(data['old'],addr,task)
        for order in ('AB','BA'):
            stages=[pack(data[k],addr,task) for k in order]
            for method in METHODS:
                result['/'.join((task,order,method))]=adapt(source,old,stages,method)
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
    print('Locked sequential gate states',len(result))
