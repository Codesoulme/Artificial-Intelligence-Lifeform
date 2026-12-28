"""Measure constant and changed trajectories and compute the exact training means."""
from pathlib import Path
import sys
from train import read,save,digest,ROOT,fit_model,reference,samples,SHIFTS,np


def infer(params,bits):
    w,v=params
    state=np.zeros(12)
    result=[]
    for x in bits:
        state=np.tanh(np.concatenate([state,[2*x-1,1]])@w)
        result.append(float(1/(1+np.exp(-(state@v[:-1]+v[-1])))))
    return result


def conditional():
    result={}
    for shift in SHIFTS:
        for b in (0,1):
            raw=(np.full(16,b),np.repeat(np.arange(3,7),4),np.tile(np.arange(4),4))
            x,targets=samples(raw,shift)
            for m,y in targets.items():
                result[f'{shift}/{m}/{b}']=[float(y[i,(x[:i+1]==b).all(0)].mean()) for i in range(9)]
    return result


def run(dest,seed,fit):
    models,trace=fit_model(int(seed))
    old=reference(int(seed))[0]['separate']
    result={k:{name:infer(w,bits) for name,bits in fit.items()} for k,w in models.items()}
    ref={str(b):infer(old,[b]*12) for b in (0,1)}
    folder=ROOT.parent/'subsequent_1312/results'
    records=read(folder/'records.json')
    for f in ('fit.json',seed+'.json.gz'):
        assert digest(folder/f)==records[f]
    base=read(folder/'fit.json')['12']['initial']
    stored=read(folder/(seed+'.json.gz'))['rows']['12/random/steady']['separate']
    for seq,initial in zip(stored,base,strict=True):
        assert np.allclose(seq,np.array([ref[str(y)] for y in initial]).T,rtol=0,atol=1e-9)
    save(dest,seed+'.json.gz',dict(trace=trace,records=result,ref=ref,conditional=conditional()))
    print('Matched trajectories and supervision',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
