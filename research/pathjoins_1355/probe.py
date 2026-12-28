"""Isolated solver receives only the teaching examples and queries."""
from pathlib import Path
import sys
from train import read,save,archive,np,logits,features,cases,solve,pool,teacher


def run(dest,seed,cfg):
    params=list(map(np.array,archive('inversion_1353',seed+'.json.gz')['learned']['full']))
    rows={}
    for mode,size,p,ids,tests in cases(seed,cfg):
        bank=pool(size)
        qs=[bank[i] for i in ids]
        answers=[teacher(p,q) for q in qs]
        scores=None
        if size==3:
            scores=logits(params,features(np.array([ids]),np.array([answers]),'full'))[0].tolist()
        record=solve(size,qs,answers,tests,scores)
        rows[f'{mode}/{p}']=dict(ids=ids,answers=answers,tests=tests,scores=scores,**record)
    save(dest,seed+'.json.gz',rows)
    print('Recorded path comparisons',seed,len(rows))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,path=sys.argv[1:]
    run(Path(dest),seed,read(Path(path)))