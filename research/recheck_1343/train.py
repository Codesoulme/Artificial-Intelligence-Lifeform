"""Learn a query policy from past net repairs, without current reports."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from budgeted_1342.train import read,save,digest,SEEDS,fingerprint,learn
MAIN='learned'
ARMS=(MAIN,'order','uncertain','product','analytic')
CASES=('independent','mixed','echo','single','double')


def train():
    return dict(seeds=[2761343,2761344],count=8192,widths=[6,8])


def histories(seed,n):
    rng=np.random.default_rng(seed)
    state=rng.integers(2,size=(n,3)).astype(bool)
    h=[]
    for i in range(12):
        h.append(rng.random((n,3))<np.where(state,.9,.2))
        state^=rng.random((n,3))<.04
    return h,state,rng


def reports(seed,n,k):
    _,state,rng=histories(seed,n)
    y=rng.integers(k,size=n)
    ok=rng.random(state.shape)<np.where(state,.9,.2)
    vals=(y[:,None]+(~ok)*rng.integers(1,k,size=(n,3)))%k
    return vals,y,rng.random(n)<.5


def probabilities(h,theta):
    hi,lo,rate=theta
    p=np.full(h[0].shape,.5)
    for yes in h:
        a=p*np.where(yes,hi,1-hi)
        b=(1-p)*np.where(yes,lo,1-lo)
        p=rate+(1-2*rate)*a/(a+b)
    return lo+p*(hi-lo)


def rounded(p):
    return np.rint(1e7*p).astype(int)


def features(p):
    a,b,c=p.T
    x,l,h=1-a,np.minimum(b,c),np.maximum(b,c)
    return np.column_stack([np.ones(len(p)),x,l,h,l*h,x*l,x*h,x*l*h,l*l,h*h,x*x])


def fuse(obs,p,k,third):
    weights=np.ones((len(obs),k))
    for j in range(3):
        f=(k-1)*p[:,j]/(1-p[:,j])
        weights[np.arange(len(obs)),obs[:,j]]*=np.where(third,f,1.) if j==2 else f
    top=rounded(weights.max(1)/weights.sum(1))
    acts=np.where(top>=7500000,weights.argmax(1),-1)
    return np.column_stack([acts,top])


def witness(k):
    p=np.full((1,3),.8)
    obs=np.array([[0,1,1]])
    assert fuse(obs,p,k,True)[0,0]==1 and fuse(obs,p,k,False)[0,0]==-1


def samples(seed,theta):
    data_seed=900000+seed
    h,_,_=histories(data_seed,32768)
    p=probabilities(h,theta)
    v,y,_=reports(data_seed,32768,6)
    keep=rounded(p[:,0])>=7500000
    out=fuse(v[keep],p[keep],6,True)[:,0]
    old=v[keep,0]
    correct=y[keep]
    target=((out==correct)&(old!=correct)).astype(float)
    target[(out!=correct)&(out>=0)&(old==correct)]=-1.
    return features(p[keep]),target


def fit_model(seed):
    theta=learn(seed)
    x,target=samples(seed,theta)
    coef=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@target)
    assert abs(x.T@(x@coef-target)+coef).max()<1e-7
    return dict(theta=theta,coef=coef.tolist(),n=len(x),
                repairs=int((target>0).sum()),damage=int((target<0).sum()))


def rank(p,k,model):
    a,b,c=p.T
    eligible=np.flatnonzero(rounded(a)>=7500000)
    limit=len(eligible)//4
    w=(k-1)*p/(1-p)
    other=w[:,1]*w[:,2]
    flip=rounded(other/(other+w[:,0]+k-2))>=7500000
    scores=dict(learned=features(p)@model['coef'],order=np.zeros(len(p)),
                uncertain=1-a,product=b*c,analytic=flip*((1-a)*b*c-a*(1-b)*(1-c)/(k-1)))
    return {m:eligible[np.argsort(-rounded(v[eligible]),kind='stable')[:limit]].tolist()
            for m,v in scores.items()}


def replay(old,idx,review,p,k,case,echo):
    obs=np.column_stack([old[idx,0],review])
    twin=echo if case in ('mixed','double') else np.full(len(idx),case in ('echo','single'))
    obs[twin,2]=obs[twin,1]
    take=np.ones(len(idx),bool) if case=='double' else ~twin
    if case=='single':
        obs[:,2]=(obs[:,1]+1)%k
    result=old.copy()
    result[idx]=fuse(obs,p[idx],k,take)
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
    print('Locked evaluation archives',len(result))
