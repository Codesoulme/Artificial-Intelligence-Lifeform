"""Independent one-person implementation. The same observation updates both beliefs."""
import math
from functools import lru_cache
import run1195 as x
import planner1193 as selector


def source_prior(model):
    v=model['selector']['prior'][:16]
    return [p/sum(v) for p in v]


def start(model):
    mass=model['mass'];state=selector.start(model['selector'])
    prior=[mass[0]*p for p in source_prior(model)]+[u/2 for u in mass[1:9] for _ in range(2)]+[mass[9]]
    return dict(state,model=x.digest(model),belief=prior,age=3)


@lru_cache(None)
def emissions(params,pair):
    base=selector.likelihood(params,pair)[:16]
    for acc,_ in x.SPECS:
        for p in (acc,1-acc):base.append([p/2,(1-p)/2,(1-p)/2,p/2])
    return base+[[.25]*4]


def transition(w,source):
    total=sum(w[:16]);new=[.92*w[i]+.06*w[15-i]+.02*total*source[i] for i in range(16)]
    for i,(_,h) in enumerate(x.SPECS):
        a,b=w[16+2*i:18+2*i];new.extend([(1-h)*a+h*b,h*a+(1-h)*b])
    return new+[w[-1]]


def plan(t,pair,tie,state,model):
    base=selector.plan(t,pair,tie,state,model['selector']);belief=state['belief']
    table=emissions(tuple(model['selector']['param']),tuple(pair))
    probs=[math.fsum(w*v for w,v in zip(belief,col,strict=True)) for col in zip(*table)]
    same=sum(w*(line[0]+line[3]) for w,line in zip(belief[16:32],table[16:32]))
    opposite=sum(belief[16:32])-same
    bonus=.48*min(same,opposite)*min(3,state['age'])/3*min(3,15-t)/3
    ids=min(base['options'],key=lambda a:round(a['score']-bonus,10) if len(a['check'])==2 else a['score'])['check']
    a,b,c,d=probs;marg=[c+d,b+d];wait=False;pause=[]
    if not ids:pause=[int(v>.25+1e-12) for v in marg]
    if len(ids)==1:
        j=ids[0];other=marg[1-j];dist=[1-marg[j],marg[j]]
        cond=[(c if j else b)/dist[0],d/dist[1]]
        later=.01+sum(m*min(.25,q) for m,q in zip(dist,cond))
        wait=later<min(.25,other)-1e-12
        pause=[int(v>.25+1e-12) for v in (cond if wait else [other,other])]
    return dict(check=ids,wait=wait,pause=pause,pair=pair,joint=probs,bonus=bonus,unadjusted=base)


def receive(state,q,answers,model):
    new=selector.receive(state,q,answers,model['selector']);ids=q['check']
    table=emissions(tuple(model['selector']['param']),tuple(q['pair']))
    valid=[k for k in range(4) if all(((k>>(1-j))&1)==v for j,v in zip(ids,answers,strict=True))]
    w=[v*sum(line[k] for k in valid) for v,line in zip(state['belief'],table,strict=True)]
    z=sum(w);belief=transition([v/z for v in w],source_prior(model))
    assert abs(sum(belief)-1)<1e-10
    return dict(new,belief=belief,age=1 if len(ids)==2 else state['age']+1)
