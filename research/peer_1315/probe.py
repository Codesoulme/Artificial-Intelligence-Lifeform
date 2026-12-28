"""Score streams before any use of the hidden value in evaluation."""
from pathlib import Path
import sys
from train import read,save,fit_model,np,material


def infer(weights,x):
    w,v=weights
    h=np.zeros((len(x),12))
    out=[]
    for bit in x.T:
        h=np.tanh(np.column_stack([h,bit*2-1,np.ones(len(x))])@w)
        out.append(1/(1+np.exp(-(h@v[:-1]+v[-1]))))
    return np.stack(out,axis=1)


def run(dest,seed,fit):
    models,trace=fit_model(int(seed))
    records={}
    for lag in (0,8):
        a,b,_=material(fit,lag)
        # Store single-source scores once for each distinct observable history.
        patterns=np.unique(np.vstack([a,b]),axis=0)
        keys=[''.join(map(str,row)) for row in patterns]
        records[str(lag)]={m:dict(zip(keys,infer(w,patterns).tolist())) for m,w in models.items()}
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Measured source histories',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
