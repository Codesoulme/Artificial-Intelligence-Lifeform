"""Independent scalar planner for real individuals and verification of the vectorized policy."""
import math
from functools import lru_cache
import run1193 as x


def start(model):return dict(p=model['prior'],excess=0,model=x.digest(model))


@lru_cache(None)
def likelihood(param,pair):
    lo,hi,s=param
    rows=[]
    for h in range(16):
        a,b=[hi if h&(1<<i) else lo for i in pair]
        rows.append([(1-a)*(1-b),(1-a)*b,a*(1-b),a*b])
    for p in (s,1-s,.5):rows.append([p/2,(1-p)/2,(1-p)/2,p/2])
    return rows


@lru_cache(None)
def projection(param,pair,idx):
    rows=likelihood(param,pair)
    if idx<2:rows=[[sum(v for k,v in enumerate(row) if (k>>(1-idx))&1==bit) for bit in (0,1)] for row in rows]
    return list(zip(*rows)),[sum(v*math.log(v) for v in row) for row in rows]


def plan(t,pair,tie,state,model,timing=True,target=True):
    param=tuple(model['param']);pr=state['p'];excess=state['excess']
    def moment(values):return math.fsum(a*b for a,b in zip(values,pr,strict=True))
    def predict(idx):
        mat,neg=projection(param,tuple(pair),idx)
        pred=[moment(row) for row in mat]
        return pred,moment(neg)-sum(v*math.log(v) for v in pred)
    (a,b,c,d),both=predict(2)
    marg=[c+d,b+d];price=.25+.035*excess
    options=[]
    for key in ([tie],[1-tie],[0,1],[]):
        n=len(key);wait=False;pause=[]
        if abs(excess+n-1)>min(2,15-t):continue
        if n==0:
            cost=sum(min(.25,v) for v in marg);gain=0.;pause=[int(v>.25+1e-12) for v in marg]
        elif n==2:cost=0.;gain=both
        else:
            j=key[0];dist,gain=predict(j);other=marg[1-j]
            cond=[(c if j else b)/dist[0],d/dist[1]]
            later=.01+sum(w*min(.25,v) for w,v in zip(dist,cond))
            now=min(other,.25);wait=later<now-1e-12;cost=min(now,later)
            pause=[int(v>.25+1e-12) for v in (cond if wait else [other,other])]
        score=cost+price*n+.015*abs(n-1)-.12*(15-t)/16*gain
        bonus=.5*sum(marg[i]-.5 for i in key)
        options.append(dict(check=key,wait=wait,pause=pause,loss=cost,info=gain,
                            original=round(score,10),bonus=bonus,score=round(score-bonus,10)))
    size=len(min(options,key=lambda a:a['score' if timing else 'original'])['check'])
    best=min((a for a in options if len(a['check'])==size),key=lambda a:a['score' if target else 'original'])
    return dict(check=best['check'],wait=best['wait'],pause=best['pause'],pair=pair,options=options,joint=[a,b,c,d])


def receive(state,q,answers,model):
    ids=q['check'];assert len(ids)==len(answers)
    rows=likelihood(tuple(model['param']),tuple(q['pair']))
    allowed=[i for i in range(4) if all(((i>>(1-j))&1)==v for j,v in zip(ids,answers))]
    unnorm=[p*sum(row[k] for k in allowed) for row,p in zip(rows,state['p'])]
    def opposite(i):return 15-i if i<16 else 33-i if i<18 else 18
    mass=sum(unnorm)
    new=[(.92*u+.06*unnorm[opposite(i)])/mass+.02*model['prior'][i] for i,u in enumerate(unnorm)]
    assert abs(sum(new)-1)<1e-10
    return dict(p=new,excess=state['excess']+len(ids)-1,model=state['model'])
