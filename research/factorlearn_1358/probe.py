"""Run matched active and fixed-menu evaluations."""
from pathlib import Path
import sys
from train import (read,save,SEEDS,np,ARMS,PROBS,archive,fit,scenes,pool,matrix,
                   policy,teacher,answer,tensors,forecast)


def choose(prob):
    return min(range(8),key=lambda i:abs(prob[i]-500000))


def episode(mode,params,legacy,p,initial,menus,tests,size,bank,enc,ref):
    ids=initial.copy()
    ys=[teacher(p,bank[i]) for i in ids]
    report=[]
    for menu in menus:
        if mode=='balance':
            keep=(ref[ids]==np.array(ys)[:,None]).all(0)
            ones=ref[menu][:,keep].sum(1)
            scores=np.minimum(ones,keep.sum()-ones).tolist()
            k=scores.index(max(scores))
        elif mode=='legacy':
            k,scores=policy('learn',[bank[i] for i in menu],[bank[i] for i in ids],ys,size,legacy)
        elif mode=='random':
            scores={m:forecast(m,params,bank,enc,ids,ys,menu,size) for m in PROBS}
            k=0
        else:
            scores=forecast(mode,params,bank,enc,ids,ys,menu,size)
            k=choose(scores)
        i=menu[k]
        ids.append(i)
        ys.append(teacher(p,bank[i]))
        report.append(dict(chosen=k,scores=scores))
    return dict(ids=ids,ys=ys,report=report,**answer([bank[i] for i in ids],ys,size,tests))


def run(dest,seed,cfg):
    u=cfg['seeds'][SEEDS.index(int(seed))]
    learned=fit(u,cfg)
    params=np.array(learned['params'])
    legacy=list(map(np.array,archive('questionvalue_1356',seed+'.json.gz')['nets']['learn']))
    records={}
    for size in (3,5):
        bank=pool(size)
        enc=tensors(bank,size)
        ref=matrix(bank,size)
        records[str(size)]=[{m:episode(m,params,legacy,p,init,menus,tests,size,bank,enc,
                ref if m=='balance' else None) for m in ARMS}
                for p,init,menus,tests in scenes(cfg['test'],cfg,size,False)]
    save(dest,seed+'.json.gz',dict(learned=learned,records=records))
    print('Learned shared updates',seed,learned['params'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,path=sys.argv[1:]
    run(Path(dest),seed,read(Path(path)))