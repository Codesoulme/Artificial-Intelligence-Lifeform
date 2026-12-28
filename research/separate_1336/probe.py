"""Save only the evidence and quantized candidate probabilities."""
from pathlib import Path
import sys
from train import read,save,fit_model,tasks,memory,infer,np


def run(dest,seed,fit):
    models,trace=fit_model(int(seed))
    records={}
    for key,rows,_,_ in tasks(fit['test']):
        mem=memory(rows)
        n=len(rows)*2//3
        twin=[((n-1-j,e),2000-y) for (j,e),y in reversed(rows)]
        full={}
        prior={}
        for name,params in models.items():
            full[name]=infer(mem.active(),params)['p']
            mirror=infer(twin,params)['p']
            assert np.max(abs(np.array(mirror)[::-1,::-1]-np.array(full[name])))<=1
            prior[name]=infer(rows[:n],params)['p']
        records[key]=dict(state=mem.snapshot(),full=full,prior=prior)
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Held-out records',seed,len(records))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
