"""Scalar personal planner. Store the remaining block quota across a restart."""
import math
import run1196 as x
import planner1195 as belief
import planner1193 as selector


def start(model):return dict(belief.start(model),left=[1,2,1])


def plan(t,pair,tie,state,model):
    prior=selector.plan(t,pair,tie,state,model['selector']);w=state['belief'];left=state['left']
    choices=[a for a in prior['options'] if len(a['check'])==1]
    # The last step can force a double or a skip, whose continuation value is zero.
    j=min(choices,key=lambda a:a['score'])['check'][0] if choices else tie
    assert choices or (t==15 and not left[1])
    table=belief.emissions(tuple(model['selector']['param']),tuple(pair))
    raw=[math.fsum(v*u for v,u in zip(w,col,strict=True)) for col in zip(*table)]
    contrast=sum(m*(2*(row[0]+row[3])-1) for m,row in zip(w[16:32],table[16:32],strict=True))
    age=state['age'];shrink=.7**(age-1)
    joint=[u+(shrink-1)*contrast*sign/4 for u,sign in zip(raw,(1,-1,-1,1),strict=True)]
    a,b,c,d=joint;marg=[c+d,b+d];p=marg[j];other=marg[1-j]
    cond=[(c if j else b)/(1-p),d/p]
    later=.01+(1-p)*min(cond[0],.25)+p*min(cond[1],.25)
    now=[sum(min(.25,v) for v in marg),min(later,.25,other)-.5*p,-.5*sum(marg)]
    features=[1.,t/15,age/8,sum(w[:16]),sum(w[16:32]),abs(contrast),p,other,*now,abs(p-other)]
    code=100*left[0]+10*left[1]+left[2];costs={}
    for n in (1,2,0):
        if not left[n]:continue
        weights=model['weights'][f'{code}-{n}']
        costs[str(n)]=round(now[n]+math.fsum(u*v for u,v in zip(features,weights,strict=True)),8)
    size=int(min(costs,key=costs.get));ids=([],[j],[0,1])[size];wait=False;pause=[]
    if not ids:pause=[int(v>.25+1e-12) for v in marg]
    if len(ids)==1:
        wait=later<min(.25,other)-1e-12
        pause=[int(v>.25+1e-12) for v in (cond if wait else [other,other])]
    return dict(check=ids,wait=wait,pause=pause,pair=pair,joint=joint,raw=raw,shrink=shrink,
                scores=costs,unadjusted=prior)


def receive(state,q,answers,model):
    new=belief.receive(state,q,answers,model);left=state['left'].copy();left[len(answers)]-=1
    assert min(left)>=0 and new['excess']==left[0]-left[2]
    return dict(new,left=left if any(left) else [1,2,1])
