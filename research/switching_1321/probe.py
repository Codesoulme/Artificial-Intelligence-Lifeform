"""Predict from two streams without change markers."""
from pathlib import Path
import sys
from train import read,save,np,estimate,samples,filter_all,HAZARD


def run(dest,seed,fit):
    params=estimate(samples(int(seed)))
    records={}
    for case,item in fit.items():
        a,b=np.array(item['a']),np.array(item['b'])
        records[case]={}
        for m,hazard in HAZARD.items():
            p,r=filter_all(a,b,params,hazard)
            records[case][m]=dict(p=p.tolist(),mass=r.tolist())
    save(dest,seed+'.json.gz',dict(params=params,records=records))
    print('Source transitions',seed,params)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
