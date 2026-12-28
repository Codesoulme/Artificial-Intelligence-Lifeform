"""Shared neural scoring of answers from observed change and agreement counts."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from donors_1333.train import read,save,digest,SEEDS,fingerprint,Evidence,memory
MAIN='learned'
CASES=('stable','sparse','shared','private','block')
SIMPLE=('frozen','pool','latest','patch','propagate')
ARMS=(*SIMPLE,'bayes',MAIN)


def train():
    return dict(seed=761334,count=48,widths=[6,8])


def tasks(fit):
    rng=np.random.default_rng(fit['seed'])
    for k in fit['widths']:
        n=3*k
        for i in range(fit['count']):
            vocab=rng.permutation(1000)[:k]
            old=rng.permutation(n)%k
            positions=rng.permutation(n)[:n//2]
            own=(old+rng.integers(1,k,n))%k
            group=(np.arange(k)+rng.integers(1,k,k))%k
            rare=rng.random(n)<.2
            block=rng.permutation(k)<k//2
            modes=[old,np.where(rare,own,old),group[old],own,np.where(block[old],group[old],old)]
            for case,new in zip(CASES,modes):
                rows=[((j,0),int(vocab[s])) for j,s in enumerate(old)]
                rows.extend(((int(j),1),int(vocab[new[j]])) for j in positions)
                yield f'{k}/{case}/{i}',rows,vocab[new].tolist()


def features(old,updates,query,k):
    # Each row describes a single queried object and its available observations.
    ids=np.arange(len(old))
    before=old[ids,query,None]
    now=updates[ids,query,None]
    known=updates>=0
    onehot=updates[:,:,None]==np.arange(k)
    related=old==before
    ii,jj=np.triu_indices(old.shape[1],1)
    paired=known[:,ii]&known[:,jj]&(old[:,ii]==old[:,jj])
    equal=updates[:,ii]==updates[:,jj]
    counts=[(related&known).sum(1,keepdims=True),(onehot&related[:,:,None]).sum(1),
        known.sum(1,keepdims=True),(old==updates).sum(1,keepdims=True),
        (known&(old!=updates)).sum(1,keepdims=True),(paired&equal).sum(1,keepdims=True),
        (paired&~equal).sum(1,keepdims=True)]
    parts=[np.ones((len(old),1)),before==np.arange(k),now==np.arange(k),now>=0]
    return np.stack(np.broadcast_arrays(*parts,*[np.log1p(x.astype(float)) for x in counts]),axis=-1)


def batch(rng):
    old=np.tile(np.arange(18)%6,(64,1))
    kinds=rng.integers(4,size=(64,1))
    own=(old+rng.integers(1,6,size=old.shape))%6
    common=(np.arange(6)+rng.integers(1,6,size=(64,6)))%6
    rare=rng.random(old.shape)<.2
    new=np.select([kinds==0,kinds==1,kinds==2],[old,np.where(rare,own,old),np.tile(common,(1,3))],own)
    known=rng.random(old.shape).argsort(1)<9
    query=rng.integers(18,size=64)
    return features(old,np.where(known,new,-1),query,6),new[np.arange(64),query]


def forward(params,f):
    w,v=params
    a=np.tanh(f@w)
    s=a@v
    e=np.exp(s-s.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True),a


def gradient(params,f,target):
    p,a=forward(params,f)
    loss=-np.log(p[np.arange(len(f)),target]).mean()
    delta=(p-np.eye(p.shape[1])[target])/len(f)
    da=delta[:,:,None]*(1-a*a)*params[1]
    return float(loss),[f.reshape(-1,11).T@da.reshape(-1,16),a.reshape(-1,16).T@delta.ravel()]


def fit_model(seed):
    rng=np.random.default_rng(seed)
    params=[rng.normal(0,.18,(11,16)),rng.normal(0,.18,16)]
    avg=[0,0]
    sq=[0,0]
    trace=dict(gradient=[],loss=[])
    for step in range(1,601):
        sample=batch(rng)
        loss,grads=gradient(params,*sample)
        if step in (1,150,300,600):
            trace['loss'].append(loss)
        if step==1:
            for w,g in zip(params,grads):
                idx=np.unravel_index(abs(g).argmax(),g.shape)
                start=w[idx]
                w[idx]=start+1e-5
                hi=gradient(params,*sample)[0]
                w[idx]=start-1e-5
                lo=gradient(params,*sample)[0]
                w[idx]=start
                trace['gradient'].append(float(abs(g[idx]-(hi-lo)/2e-5)))
            assert max(trace['gradient'])<1e-6
        for j,(w,g) in enumerate(zip(params,grads)):
            avg[j]=.9*avg[j]+.1*g
            sq[j]=.999*sq[j]+.001*g*g
            w-=.015*(avg[j]/(1-.9**step))/(np.sqrt(sq[j]/(1-.999**step))+1e-8)
    return params,trace


def arrays(rows):
    prior={j:y for (j,e),y in rows if not e}
    new={j:y for (j,e),y in rows if e}
    labels=sorted(set(prior.values()))
    old=[prior[j] for j in range(len(prior))]
    return old,new,labels


def infer(rows,params):
    old,new,labels=arrays(rows)
    n,k=len(old),len(labels)
    first=np.array([labels.index(y) for y in old])
    last=np.array([labels.index(new[j]) if j in new else -1 for j in range(n)])
    f=features(np.tile(first,(n,1)),np.tile(last,(n,1)),np.arange(n),k)
    p=forward(params,f)[0]
    actions=[labels[j] if v[j]>=.75-1e-12 else -1 for v,j in zip(p,p.argmax(1))]
    return dict(actions=actions,p=np.rint(p*1e7).astype(int).tolist())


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
