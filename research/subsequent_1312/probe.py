"""Write an outer-product update after each observation in an isolated matrix."""
from pathlib import Path
import sys
from train import read,save,np,fit_model,normalize,PATHS,MODELS


def sequence(t,scenario):
    x=np.tile(np.array(t['initial'])[:,None,:],(1,12,1))
    if scenario!='steady':
        x[np.arange(32),5:7 if scenario=='burst' else 12,t['target']]^=1
    return x


def simulate(keys,order,feedback,params):
    w,v=params
    B,n,d=keys.shape
    state=np.zeros((B,d,12))
    i=np.arange(B)
    logs=[]
    for step in range(12):
        for j in range(n):
            q=order[:,step,j]
            k=keys[i,q]
            old=(k[:,None,:]@state)[:,0,:]
            x=np.column_stack([old,2*feedback[i,step,q]-1,np.ones(B)])
            value=np.tanh(x@w)
            state+=k[:,:,None]*(value-old)[:,None,:]
        logits=((keys@state)@v[:-1])+v[-1]
        logs.append(1/(1+np.exp(-logits)))
    state.fill(0.)
    return np.stack(logs,axis=1)


def run(dest,seed,fit):
    params,trace=fit_model(int(seed))
    out={}
    for width,t in fit.items():
        n=int(width)
        keys=np.array(t['keys'])
        order=np.array(t['order'])
        q=np.array(t['target'])
        i=np.arange(len(keys))
        neighbor=(q+1)%n
        close=keys.copy()
        a,b=keys[i,q],keys[i,neighbor]
        close[i,neighbor]=.8*a+.6*normalize(b-a*(a*b).sum(1,keepdims=True))
        identity=np.tile(np.eye(n),(len(keys),1,1))
        for mode,x in [('random',keys),('near',close)]:
            for case in PATHS:
                y=sequence(t,case)
                rec={}
                for m in MODELS:
                    prob=simulate(x if m=='assoc' else identity,order,y,params['separate' if m=='separate' else 'assoc'])
                    assert np.isfinite(prob).all()
                    rec[m]=prob.tolist()
                out[f'{width}/{mode}/{case}']=rec
    save(dest,seed+'.json.gz',dict(trace=trace,rows=out))
    print('Measured sequential recall',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
