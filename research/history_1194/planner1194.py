"""Streaming individual. The selector never consumes learned responses or unobserved labels."""
import math
import numpy as np
import run1194 as x
import planner1193 as selector


def start(model):
    state=selector.start(model['selector'])
    return dict(state,model=x.digest(model),history=[[0.]*4 for _ in range(5)])


def vector(history,pair):
    f=[]
    for a,n,b,m in history:f.append([a/(1+n),n/(1+n),b/(1+m),m/(1+m)])
    pool=[sum(abs(v) for v in col)/4 for col in zip(*f[:4])]
    return [f[i]+f[j]+pool+f[4] for i,j in (pair,pair[::-1])]


def joint(history,pair,weights):
    u,b,v,c=weights
    h=np.tanh(np.einsum('ij,jk->ik',vector(history,pair),u)+b)
    (l,d),(r,e)=np.einsum('ij,jk->ik',h,v)+c
    g=(d+e)/2
    masses=[math.exp(sign*l+other*r+sign*other*g) for sign in (-1,1) for other in (-1,1)]
    return [z/sum(masses) for z in masses]


def plan(t,pair,tie,state,model,weights=None):
    base=selector.plan(t,pair,tie,state,model['selector']);ids=base['check']
    probs=joint(state['history'],pair,weights if weights is not None else model['weights'])
    a,b,c,d=probs;marg=[c+d,b+d];wait=False;pause=[]
    if not ids:pause=[int(v>.25+1e-12) for v in marg]
    if len(ids)==1:
        j=ids[0];other=marg[1-j];dist=[1-marg[j],marg[j]]
        cond=[(c if j else b)/dist[0],d/dist[1]]
        later=.01+sum(m*min(.25,q) for m,q in zip(dist,cond))
        wait=later<min(.25,other)-1e-12
        pause=[int(v>.25+1e-12) for v in (cond if wait else [other,other])]
    return dict(check=ids,wait=wait,pause=pause,pair=pair,joint=probs,selector=base)


def advance(history,observed):
    out=[]
    for i,(a,n,b,m) in enumerate(history):
        y=observed.get(i,0);k=int(i in observed)
        out.append([a+y,n+k,.65*b+y,.65*m+k])
    return out


def receive(state,q,answers,model):
    assert q['check']==q['selector']['check'] and q['pair']==q['selector']['pair']
    new=selector.receive(state,q,answers,model['selector'])
    observed={q['pair'][i]:2*y-1 for i,y in zip(q['check'],answers,strict=True)}
    if len(answers)==2:observed[4]=1 if answers[0]==answers[1] else -1
    return dict(new,history=advance(state['history'],observed))
