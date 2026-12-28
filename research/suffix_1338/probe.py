"""Store prefix states and check whether pairs can be evaluated independently."""
from pathlib import Path
import sys
from train import read,save,fit_model,tasks,predict,capture,fingerprint,np


def run(dest,seed,fit):
    models,trace=fit_model(int(seed))
    records={}
    for key,prefix,tails in tasks(fit):
        paths={}
        for name,params in models.items():
            _,base=predict(params,prefix)
            saved=dict(prefix=prefix.astype(int).tolist(),state=base.tolist())
            by_length={}
            for m,tail in tails.items():
                suffix=np.repeat(tail[:,None],2,axis=1)
                x=np.vstack([prefix,suffix])
                p,_=predict(params,x)
                solo=np.array([predict(params,x[:,j:j+1])[0][0] for j in range(2)])
                reverse=predict(params,x[:,::-1])[0][::-1]
                assert capture(p)==capture(solo)==capture(reverse)
                assert capture(p)==capture(predict(params,suffix,base.copy())[0])
                assert np.array_equal(predict(params,x[:len(prefix)])[1],base)
                by_length[str(m)]=capture(p)
            paths[name]=dict(body=saved,checksum=fingerprint(saved),results=by_length)
        records[key]=paths
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Captured pairs',seed,len(records))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
