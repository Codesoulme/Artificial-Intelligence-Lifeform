"""Record the teaching prefix and compare renamed tasks with the same learner."""
from pathlib import Path
import sys
from train import read,save,fit_model,tasks,memory,infer,np


def run(dest,seed,fit):
    weights,trace=fit_model(int(seed))
    models={'learned':weights['learned']}
    records={}
    for key,rows,qs,_ in tasks(fit):
        mem=memory(rows)
        state=mem.snapshot()
        full=infer(mem,models,qs)
        def rename(x):
            return x[:3]+x[3:][::-1]
        twin=memory([(rename(x),1200-y) for x,y in rows])
        check=infer(twin,models,list(map(rename,qs)))
        for m,z in full.items():
            assert check[m]['actions']==[1200-v if v>=0 else -1 for v in z['actions']]
            assert np.max(abs(np.array(check[m]['p'])[:,[5,4,3,2,1,0,6]]-np.array(z['p'])))<=1
        records[key]=dict(state=state,full=full,short=infer(memory(rows[:-4]),models,qs))
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Recorded episodes',seed,len(records))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
