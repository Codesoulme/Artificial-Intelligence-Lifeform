"""Store the matched evidence for all decoders after a single acquisition run."""
from pathlib import Path
import sys
from train import read,save,fit_model,tasks,memory,path,infer


def run(dest,seed,fit):
    weights,trace=fit_model(int(seed))
    models={'learned':weights['learned']}
    records={}
    for key,lessons,pool,labels,questions,_,_,_ in tasks(fit):
        mem,order,highs=path(lessons,models,pool,labels.__getitem__,fit['threshold'])
        before=infer(memory(lessons),models,questions)
        after=infer(mem,models,questions) if order else before
        records[key]=dict(order=order,highs=highs,state=mem.snapshot(),before=before,after=after)
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Read matched observations',seed,len(records))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
