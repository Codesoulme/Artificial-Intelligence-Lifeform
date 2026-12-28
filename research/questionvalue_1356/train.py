"""Learn the incremental value of asking a question from historical outcomes."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from pathjoins_1355.train import SEEDS,read,save,digest,paths,prune,domains,sticky,merge,teacher,pool
MAIN='learn'
ARMS=(MAIN,'blind','random','rare','exclude','balance')


def train():
    return dict(seeds=[3761560,4761560],train=[p for p in range(64) if
        len({(p>>i)&3 for i in (0,2,4)})<3],episodes=1280,steps=600)


def long_set(rng,size):
    return [dict(start=int(rng.integers(2)),ops=rng.integers(size,size=4+j%8).tolist()) for j in range(32)]


def scenes(u,cfg,size,training):
    bank=pool(size)
    rng=np.random.default_rng(u+(0 if training else size*100))
    if training:
        people=cfg['train']*32
    elif size==3:
        people=[p for p in range(64) if p not in cfg['train']]*4
    else:
        people=rng.choice(1024,96,replace=False).tolist()
    for p in people:
        n=int(rng.integers(1,6)) if training else 1
        rounds=1 if training else (3 if size==3 else 6)
        ids=rng.choice(len(bank),n+rounds*8,replace=False)
        yield p,ids[:n].tolist(),ids[n:].reshape(-1,8).tolist(),long_set(rng,size)


def matrix(questions,size):
    people=np.arange(4**size)
    outputs=[]
    for q in questions:
        v=np.full(len(people),q['start'])
        for op in q['ops']:
            v=(people>>(v+2*op))&1
        outputs.append(v)
    return np.array(outputs,dtype=np.int8)


def local(history,ys,size):
    rows=prune([paths(q,v) for q,v in zip(history,ys,strict=True)])
    return rows,domains(rows,size)


def describe(q,history,table):
    w=q['ops']
    a=q['start']
    n=len(history)
    seen=[sum(h['ops'].count(op) for h in history) for op in w]
    rare=round(6*sum(seen)/len(w))
    x=[len(w)-2,int(w[0]==w[-1]),int(w[0]==w[1]),int(w[-2]==w[-1]),n/6,
       sum(h['start']==a and h['ops'][0]==w[0] for h in history)/n,
       sum(h['ops'][-1]==w[-1] for h in history)/n]
    order=[w[0],w[1] if len(w)==3 else None,w[-1]]
    x+=[sum(h['ops'].count(op) for h in history)/n for op in order]
    unknown=sticky([table],q) is None
    known=[int(unknown),sum(len(v)==1 for v in table)/len(table)]
    for op in order:
        for state in [a,1-a]:
            domain=table[2*op+state] if op is not None else []
            known.append((1 if domain[0]==a else -1) if len(domain)==1 else 0)
    return x+known,rare,unknown


def samples(u,cfg):
    bank=pool(3)
    obs=matrix(bank,3)
    x=[]
    gains=[]
    for p,ids,panels,tests in scenes(u,cfg,3,True):
        old=[bank[i] for i in ids]
        _,table=local(old,obs[ids,p].tolist(),3)
        keep=(obs[ids]==obs[ids,p,None]).all(0)
        query=matrix(tests,3)
        def count(selected):
            a=query[:,selected]
            return int((a.min(1)==a.max(1)).sum())
        start=count(keep)
        gains.append([count(keep&(obs[i]==obs[i,p]))-start for i in panels[0]])
        x.extend(describe(bank[i],old,table)[0] for i in panels[0])
    g=np.array(gains)
    spread=g.max(1)-g.min(1)
    y=(g-g.min(1)[:,None])/np.maximum(1,spread[:,None])
    y[spread==0]=.5
    return np.array(x,float),y.flatten(),gains


def learn(u,x,y,steps):
    rng=np.random.default_rng(u+1)
    weights=[rng.normal(0,.2,(18,32)),np.zeros(32),rng.normal(0,.2,32),np.zeros(1)]
    moments=[np.zeros_like(v) for v in weights]
    squares=[np.zeros_like(v) for v in weights]
    for i in range(1,steps+1):
        ix=rng.integers(len(y),size=128)
        z=x[ix]
        w,b,v,c=weights
        h=np.tanh(z@w+b)
        err=(1/(1+np.exp(-(h@v+c)))-y[ix])/len(ix)
        d=(err[:,None]*v)*(1-h*h)
        for j,grad in enumerate((z.T@d,d.sum(0),h.T@err,np.array([err.sum()]))):
            moments[j]=.9*moments[j]+.1*grad
            squares[j]=.999*squares[j]+.001*grad*grad
            weights[j]-=.004*(moments[j]/(1-.9**i))/(np.sqrt(squares[j]/(1-.999**i))+1e-8)
    return weights


def forward(params,x):
    w,b,v,c=params
    return 1/(1+np.exp(-(np.tanh(x@w+b)@v+c)))


def policy(mode,panel,history,ys,size,params):
    _,tab=local(history,ys,size)
    vectors,rarity,unknown=zip(*(describe(q,history,tab) for q in panel))
    if mode=='random':
        return 0,[]
    if mode in ('rare','exclude'):
        return min(range(8),key=lambda i:(mode=='exclude' and not unknown[i],rarity[i])),[]
    x=np.array(vectors)
    if mode=='blind':
        x[:,10:]=0
    score=np.rint(forward(params,x)*1e7).astype(int)
    return int(score.argmax()),score.tolist()


def answer(history,ys,size,tests):
    clauses,base=local(history,ys,size)
    joined,_=merge(clauses)
    tables=[[[t[i]] if i in t else [0,1] for i in range(size*2)] for t in joined]
    return dict(full=[sticky(tables,q) for q in tests],local=[sticky([base],q) for q in tests])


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
