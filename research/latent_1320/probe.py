"""Only past and current observations enter these predictions."""
from pathlib import Path
import sys
from train import read,save,fit_model,np,features,estimate,samples,filter_all,RATES


def infer(weights,x):
    w,v=weights
    h=np.zeros((x.shape[1],12))
    out=[]
    for bit in x:
        h=np.tanh(np.column_stack([h,bit])@w)
        out.append(1/(1+np.exp(-(h@v[:-1]+v[-1]))))
    return np.stack(out)


def run(dest,seed,fit):
    params=estimate(samples(int(seed)))
    known=dict(rates=RATES,enter=.08,stay=.5)
    models,trace=fit_model(int(seed))
    w=models['mixed']
    records={}
    for case,item in fit.items():
        a,b=np.array(item['a']),np.array(item['b'])
        p=.5*(infer(w,features(a,b,'mixed'))+infer(w,features(b,a,'mixed')))
        records[case]=dict(mixed=p.tolist(),
            learned=filter_all(a,b,params,[0.,.5,1.]).tolist(),
            ends=filter_all(a,b,params,[0.,1.]).tolist(),
            known=filter_all(a,b,known,[0.,.5,1.]).tolist())
    save(dest,seed+'.json.gz',dict(params=params,trace=trace,records=records))
    print('Estimated transition laws',seed,params)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
