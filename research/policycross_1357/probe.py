"""Match the same menus across frozen models and controls."""
from pathlib import Path
import sys
from train import ARMS,read,save,pool,matrix,batches,models
from questionvalue_1356.probe import episode


def run(dest,seed,cfg):
    nets=models()
    records={}
    for key,size,stream in batches(cfg,seed):
        bank=pool(size)
        ref=matrix(bank,size)
        rows=[]
        for p,init,menus,tests in stream:
            result={}
            for name in ARMS:
                m='learn' if name in ('A','B') else 'blind' if name.startswith('blind') else name
                result[name]=episode(m,nets.get(name),p,init,menus,tests,size,bank,ref if m=='balance' else None)
            rows.append(result)
        records[key]=rows
    save(dest,seed+'.json.gz',dict(records=records))
    print('Paired frozen policy outputs',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,path=sys.argv[1:]
    run(Path(dest),seed,read(Path(path)))