"""Store compact probabilities and full-precision decisions."""
from pathlib import Path
import sys
from train import read,save,np,estimate,samples,material,predict,decide


def run(dest,seed,fit):
    params=estimate(samples(int(seed)))
    records={}
    for case,a,b,_ in material(fit):
        probs,weights=predict(a,b,params)
        records[case]=dict(weights=weights.mean(1).round(8).tolist(),
            p={m:np.rint(x*1e6).astype(int).tolist() for m,x in probs.items()},
            acts={m:decide(x).tolist() for m,x in probs.items()})
    save(dest,seed+'.json.gz',dict(params=params,records=records))
    print('Model-averaged online decisions',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
