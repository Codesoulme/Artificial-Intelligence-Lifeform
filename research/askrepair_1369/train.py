"""Learn which unasked comparison will resolve the most uncertain addresses."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from reader_1269.train import read,save,digest,archive,SEEDS
from itertools import combinations
from multiedit_1368.train import examples,constraints,chain
MAIN='learn'
METHODS=('none','random','conflict','independent','balance',MAIN)


def train():
    return dict(seeds=[3761690,4761690],steps=1200,count=1536,
                panels={'six':[5761696,6,9,128],'eight':[5761698,8,12,128],
                        'twelve':[5761702,12,18,128],'live':[6761690,6,9,8]})


def menu(r,u):
    done={(a,b) for a,b,_ in r['obs']}
    items=[pair for pair in combinations(range(len(r['old'])),2) if pair not in done]
    np.random.default_rng(u).shuffle(items)
    return items


def teacher(r):
    true=[a if j in r['bad'] else r['now'][j] for j,a in enumerate(r['old'])]
    return lambda a,b:int(true[a]==true[b])


def state(old,now,obs,table):
    n=len(old)
    def forced(a,b):
        return set(chain(n,constraints(dict(old=a,now=b,obs=obs),table)))
    undo=forced(old,now)
    hold=forced(now,old)
    assert not undo&hold
    active=[old[j] if j in undo else now[j] for j in range(n)]
    degree=[0]*n
    conflict=[0]*n
    for a,b,y in obs:
        for q in [a,b]:
            degree[q]+=1
            conflict[q]+=int((active[a]==active[b])!=y)
    return sorted(undo),sorted(hold),degree,conflict


def features(old,now,summary,pairs,table):
    undo,hold,degree,conflict=summary
    out=[]
    for a,b in pairs:
        row=[]
        options=[]
        for j in [a,b]:
            row.extend([int(j in undo),int(j in hold),degree[j]/4,conflict[j]/2])
            options.append([1] if j in undo else [0] if j in hold else [0,1])
        rel=[int(table[4*x+y]>=.5) for x in (now[a],old[a]) for y in (now[b],old[b])]
        answers=[rel[2*i+j] for i in options[0] for j in options[1]]
        p=sum(answers)/len(answers)
        free=sum(len(v)==2 for v in options)
        out.append(row+rel+[p,free,p*(1-p),p*(1-p)*free])
    return np.asarray(out,float)


def learn(cfg,u,table):
    xs=[]
    ys=[]
    for i,r in enumerate(examples(u,6,7,cfg['count'])):
        old,now,obs=r['old'],r['now'],r['obs']
        pre=state(old,now,obs,table)
        a,b=menu(r,u+10000+i)[0]
        xs.append(features(old,now,pre,[(a,b)],table)[0])
        post=state(old,now,obs+[[a,b,teacher(r)(a,b)]],table)
        ys.append(sum(len(post[j])-len(pre[j]) for j in [0,1]))
    x,y=np.asarray(xs),np.asarray(ys)
    rng=np.random.default_rng(u+1)
    params=[rng.normal(0,.2,(x.shape[1],24)),np.zeros(24),rng.normal(0,.2,24),np.zeros(1)]
    m=[np.zeros_like(p) for p in params]
    v=[np.zeros_like(p) for p in params]
    def loss():
        return float(np.mean((forward(x,params)-y)**2))
    initial=loss()
    for step in range(1,cfg['steps']+1):
        ix=rng.integers(len(x),size=128)
        w,b,t,d=params
        h=np.tanh(x[ix]@w+b)
        delta=(h@t+d-y[ix])/64
        dh=delta[:,None]*t*(1-h*h)
        for j,g in enumerate((x[ix].T@dh,dh.sum(0),h.T@delta,np.array([delta.sum()]))):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            params[j]-=.005*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
    return dict(initial=initial,final=loss(),weights=[a.tolist() for a in params],targets=ys)


def forward(x,params):
    w,b,t,d=params
    return np.tanh(x@w+b)@t+d


def play(old,now,initial,order,reply,mode,params,table):
    obs=initial[:]
    history=[]
    remaining=order[:]
    n=len(old)
    if mode=='balance':
        bits=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(bool)
        values=np.where(bits,np.array(old),np.array(now))
        for a,b,y in obs:
            values=values[(values[:,a]==values[:,b])==y]
    while True:
        summary=state(old,now,obs,table)
        undo,hold,degree,conflict=summary
        if mode=='none' or len(history)==3 or not remaining or len(undo)+len(hold)==n:
            return dict(undo=undo,hold=hold,questions=history)
        if mode=='balance':
            scores=[-abs(2*int((values[:,a]==values[:,b]).sum())-len(values)) for a,b in remaining]
        elif mode=='random':
            scores=[0]*len(remaining)
        elif mode=='conflict':
            scores=[conflict[a]+conflict[b] for a,b in remaining]
        else:
            x=features(old,now,summary,remaining,table)
            scores=x[:,14] if mode=='independent' else np.rint(1e6*forward(x,params)).astype(int)
        a,b=remaining.pop(int(np.argmax(scores)))
        y=reply(a,b)
        history.append([a,b,y])
        obs.append([a,b,y])
        if mode=='balance':
            values=values[(values[:,a]==values[:,b])==y]


def run_panel(cfg,name,net,table,visible=None):
    u,n,k,count=cfg['panels'][name]
    result=[]
    params=list(map(np.array,net['weights']))
    for i,r in enumerate(examples(u,n,k,count)):
        old,now=(r['old'],r['now']) if visible is None else visible[i]
        order=menu(r,u+10000+i)
        result.append({m:play(old,now,r['obs'],order,teacher(r),m,params,table) for m in METHODS})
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
    print('Locked instructions',len(result))
