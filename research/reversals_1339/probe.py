"""Seal prefix states and test invariance for all later observations."""
from pathlib import Path
import sys
from train import read,save,tasks,fit_model,predict,rollout,capture,np,fingerprint


def run(dest,seed,fit):
    models,trace=fit_model(int(seed))
    prefix,tails=tasks(fit)
    records={}
    for name,params in models.items():
        base=predict(params,prefix)[1]
        state=dict(h=base.tolist(),length=len(prefix))
        reads={}
        for case,x in tails.items():
            p=rollout(params,x,base)
            twin=rollout(params,x[:,::-1],base[::-1])[:,::-1]
            assert capture(p)==capture(twin)
            for t in range(16):
                alt=x.copy()
                alt[t:]*=-1
                assert np.array_equal(rollout(params,alt,base)[:t+1],p[:t+1])
            assert np.array_equal(predict(params,np.vstack([prefix,x])[:-16])[1],base)
            reads[case]=capture(p)
        records[name]=dict(state=state,checksum=fingerprint(state),reads=reads)
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Verified causal responses',seed,len(records))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
