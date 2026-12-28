"""Select one unresolved transition and propagate the two alternatives."""
from pathlib import Path
import sys
from train import read,save,solve,ITEMS,teacher,inputs,logits,features,np


def run(dest,seed,cfg):
    tests,queries,params=inputs(seed)
    results={}
    for n in cfg['lengths']:
        ids=np.array(queries)[:,:n]
        replies=np.array([[teacher(p,ITEMS[i]) for i in row] for p,row in enumerate(ids)])
        scores=logits(params,features(ids,replies,'full'))
        results[str(n)]=[dict(ids=row,feedback=ans,score=s,
                             methods=solve([ITEMS[i] for i in row],ans,s,tests))
                         for row,ans,s in zip(ids.tolist(),replies.tolist(),scores.tolist())]
    save(dest,seed+'.json.gz',results)
    print('Checked local inference',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,path=sys.argv[1:]
    run(Path(dest),seed,read(Path(path)))