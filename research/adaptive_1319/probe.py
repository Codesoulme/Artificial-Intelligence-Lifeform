"""Only past and current observations enter these predictions."""
from pathlib import Path
import sys
from train import read,save,fit_model,np,features


def infer(weights,x):
    w,v=weights
    h=np.zeros((x.shape[1],12))
    out=[]
    for bit in x:
        h=np.tanh(np.column_stack([h,bit])@w)
        out.append(1/(1+np.exp(-(h@v[:-1]+v[-1]))))
    return np.stack(out)


def run(dest,seed,fit):
    models,trace=fit_model(int(seed))
    records={}
    for case,item in fit.items():
        a,b=np.array(item['a']),np.array(item['b'])
        records[case]={}
        for m,w in models.items():
            p=.5*(infer(w,features(a,b,m))+infer(w,features(b,a,m)))
            records[case][m]=p.tolist()
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Continuous memory',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
