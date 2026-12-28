"""Train on four transition families, then read renamed and restored examples."""
from pathlib import Path
import sys
from train import read,save,fit_model,tasks,memory,infer,np


def run(dest,seed,fit):
    params,trace=fit_model(int(seed))
    records={}
    for key,rows,_ in tasks(fit):
        mem=memory(rows)
        n=len(rows)*2//3
        full=infer(mem.active(),params)
        twin=[((n-1-j,e),2000-y) for (j,e),y in reversed(rows)]
        mirror=infer(twin,params)
        assert mirror['actions']==[2000-v if v>=0 else -1 for v in reversed(full['actions'])]
        assert np.max(abs(np.array(mirror['p'])[::-1,::-1]-np.array(full['p'])))<=1
        records[key]=dict(state=mem.snapshot(),full=full,prior=infer(rows[:n],params))
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Checked conditional updates',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
