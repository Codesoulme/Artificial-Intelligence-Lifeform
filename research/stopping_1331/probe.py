"""Execute the stopped policy before an independent full query trajectory."""
from pathlib import Path
import sys
from train import read,save,fit_model,tasks,memory,path,predict


def run(dest,seed,fit):
    weights,trace=fit_model(int(seed))
    models={'learned':weights['learned']}
    records={}
    cut=fit['frozen'][seed]['threshold']
    for key,lessons,pool,labels,questions,_,_,_ in tasks(fit['test']):
        requested=[]
        def reveal(i):
            requested.append(i)
            return labels[i]
        mem,picks,scores=path(lessons,models,pool,reveal,cut)
        assert requested==picks
        saved=mem.snapshot()
        live=predict(mem,models,questions)
        _,order,highs=path(lessons,models,pool,labels.__getitem__,-1)
        assert picks==order[:len(picks)] and scores==highs[:len(scores)]
        ref=memory(lessons)
        history=[predict(ref,models,questions)]
        for i in order:
            ref.write((pool[i],labels[i]),ref.version)
            history.append(predict(ref,models,questions))
        assert live==history[len(picks)]
        records[key]=dict(order=order,highs=highs,n=len(picks),state=saved,history=history)
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Stopped and replayed',seed,len(records))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
