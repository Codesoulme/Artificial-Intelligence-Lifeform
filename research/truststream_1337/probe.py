"""Predict before updating and check that later observations cannot leak backward."""
from pathlib import Path
import sys
from train import read,save,fit_model,tasks,memory,sequence,observations,quantize,np


def run(dest,seed,fit):
    params,trace=fit_model(int(seed))
    records={}
    for key,a,b,_,_ in tasks(fit):
        signals=np.where(a==b,1.,-1.)
        p,h=sequence(params,signals)
        for t in range(len(a)):
            opposite=signals.copy()
            opposite[t:]*=-1
            assert np.array_equal(sequence(params,opposite)[0][:t+1],p[:t+1])
        twin=np.where(2000-a[:,::-1]==2000-b[:,::-1],1.,-1.)
        assert np.array_equal(twin[:,::-1],signals)
        reversed_p=sequence(params,twin)[0][:,::-1]
        gap=float(np.max(abs(reversed_p-p)))
        assert gap<=1e-12 and quantize(reversed_p)==quantize(p)
        assert np.array_equal(reversed_p>=.75,p>=.75)
        records[key]=dict(rename_gap=gap,p=quantize(p),hidden=h[8].tolist(),
                          state=memory(observations(a[:8],b[:8])).snapshot())
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Recurrent learning',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
