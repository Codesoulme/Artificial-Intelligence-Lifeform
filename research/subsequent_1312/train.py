"""Learn local memory updates using only pre-observation prediction loss."""
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from verification_1311.train import read,save,digest,SEEDS

MAIN='assoc'
MODELS=(MAIN,'isolated','separate')
METHODS=MODELS+('last','vote','agree')
PATHS=('change','burst','steady')


def normalize(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def train():
    rng=np.random.default_rng(61312)
    tasks={}
    for n in (6,12):
        keys=normalize(rng.normal(size=(32,n,48)))
        order=rng.random((32,12,n)).argsort(2)
        tasks[str(n)]=dict(keys=keys.tolist(),order=order.tolist(),
            initial=rng.integers(2,size=(32,n)).tolist(),target=rng.integers(n,size=32).tolist())
    return tasks


def batch(rng):
    key=normalize(rng.normal(size=(32,4,48)))
    similarity=key@key.transpose(0,2,1)
    init=rng.integers(2,size=(32,4))
    start=rng.integers(3,7,size=(32,4))
    duration=np.array([0,1,2,10])[rng.integers(4,size=(32,4))]
    clock=np.arange(10)[:,None,None]
    y=init^((clock>=start)&(clock<start+duration))
    order=rng.random((10,4)).argsort(1).ravel()
    labels=y[np.arange(40)//4,:,order].astype(float)
    return similarity,order,labels


def loss_grad(data,params):
    sim,order,labels=data
    w,v=params
    state=np.zeros((32,4,12))
    tape=[]
    cost=0.
    for i,q in enumerate(order):
        old=state[:,q]
        z=old@v[:-1]+v[-1]
        y=labels[i]
        error=np.zeros(32)
        if i>=4:
            cost+=(np.logaddexp(0,z)-z*y).sum()
            error=1/(1+np.exp(-z))-y
        x=np.empty((32,14))
        x[:,:12]=old
        x[:,12]=2*y-1
        x[:,13]=1.
        new=np.tanh(x@w)
        c=sim[:,:,q,None]
        state+=c*(new-old)[:,None,:]
        tape.append((q,c,x,new,error))
    grad=np.zeros_like(state)
    dw=np.zeros_like(w)
    dv=np.zeros_like(v)
    for q,c,x,new,error in reversed(tape):
        d=(grad*c).sum(axis=1)
        local=d*(1-new*new)
        dw+=x.T@local
        dv[:-1]+=x[:,:12].T@error
        dv[-1]+=error.sum()
        grad[:,q]+=local@w[:12].T-d+error[:,None]*v[:-1]
    scale=32*36
    return float(cost/scale),[dw/scale,dv/scale]


def check_grad(data,params):
    errors=[]
    for w,g in zip(params,loss_grad(data,params)[1]):
        k=np.unravel_index(abs(g).argmax(),g.shape)
        a=w[k]
        w[k]=a+1e-5
        pos=loss_grad(data,params)[0]
        w[k]=a-1e-5
        neg=loss_grad(data,params)[0]
        w[k]=a
        errors.append(float(abs(g[k]-(pos-neg)/2e-5)))
    assert max(errors)<1e-6
    return errors


def fit_model(seed):
    rng=np.random.default_rng(seed)
    weights=[rng.normal(0,.15,shape) for shape in ((14,12),(13,))]
    params={k:[v.copy() for v in weights] for k in ('assoc','separate')}
    trace={k:dict(loss=[]) for k in params}
    first={k:[np.zeros_like(v) for v in weights] for k in params}
    second={k:[np.zeros_like(v) for v in weights] for k in params}
    eye=np.tile(np.eye(4),(32,1,1))
    for step in range(1,601):
        sim,order,y=batch(rng)
        for key,values in params.items():
            data=(sim if key=='assoc' else eye,order,y)
            if step==1:
                trace[key]['gradient']=check_grad(data,values)
            cost,grads=loss_grad(data,values)
            if step in (1,100,300,600):
                trace[key]['loss'].append(cost)
            for j,g in enumerate(grads):
                a=first[key][j]
                b=second[key][j]
                a*=.9
                a+=.1*g
                b*=.999
                b+=.001*g*g
                values[j]-=.01*(a/(1-.9**step))/(np.sqrt(b/(1-.999**step))+1e-8)
    return params,trace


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
