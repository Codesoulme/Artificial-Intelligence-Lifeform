"""Inference is causal. The two-observation delay applies only during training."""
from pathlib import Path
import sys
from train import read,save,fit_model,ROOT,digest,old_cases
import numpy as np


def infer(params,bits):
    w,v=params
    state=np.zeros(12)
    result=[]
    for x in bits:
        state=np.tanh(np.concatenate([state,[2*x-1,1]])@w)
        result.append(float(1/(1+np.exp(-(state@v[:-1]+v[-1])))))
    return result


def run(dest,seed,fit):
    models,trace=fit_model(int(seed))
    results={k:{name:infer(w,bits) for name,bits in fit.items()} for k,w in models.items()}
    folder=ROOT.parent/'timing_1313/results'
    f=seed+'.json.gz'
    assert digest(folder/f)==read(folder/'records.json')[f]
    old=read(folder/f)['records']
    gaps={}
    for k,shift in [('early','0'),('late','2')]:
        ref=old[shift+'/latent']
        assert set(ref)==set(old_cases())
        gaps[k]=max(abs(a-b) for name in ref for a,b in zip(ref[name],results[k][name],strict=True))
    save(dest,f,dict(trace=trace,records=results,gaps=gaps))
    print('Compared observed and hidden labels',seed,gaps)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
