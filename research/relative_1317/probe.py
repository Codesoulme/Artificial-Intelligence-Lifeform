"""Causal readout in the original coordinates, indexed by ordered histories."""
from pathlib import Path
import sys
from train import read,save,fit_model,np,material,features


def infer(weights,x,anchor):
    w,v=weights
    h=np.zeros((len(anchor),12))
    out=[]
    for bit in x:
        h=np.tanh(np.column_stack([h,bit])@w)
        p=1/(1+np.exp(-(h@v[:-1]+v[-1])))
        out.append(np.where(anchor,1-p,p))
    return np.stack(out,axis=1)


def run(dest,seed,fit):
    models,trace=fit_model(int(seed))
    records={}
    for lag in (0,8):
        a,b,_=material(fit,lag)
        patterns=np.unique(np.vstack([2*a+b,3*a]),axis=0)
        keys=[''.join(map(str,row)) for row in patterns]
        left,right=patterns//2,patterns%2
        records[str(lag)]={}
        for m,w in models.items():
            x=features(left,right,m)
            assert np.array_equal(x,features(right,left,m))
            records[str(lag)][m]=dict(zip(keys,infer(w,x,left[:,0]).tolist()))
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Measured relative memory',seed,trace['track'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
