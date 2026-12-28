"""Apply local edits and checkpoint after the second withdrawal."""
from pathlib import Path
import sys
import json
from train import (np,read,save,estimate,samples,EditableMemory,histories,change,
                   readings,matrix_bytes,KEYS)


def denied(model,op):
    before=model.snapshot()
    try:
        op()
    except ValueError:
        assert model.snapshot()==before
        return
    raise AssertionError('invalid operation accepted')


def run(dest,seed,fit):
    params=estimate(samples(int(seed)))
    records={}
    for name,books,good,extra in histories(fit):
        n=len(books['a'])
        model=EditableMemory(params)
        for i in range(n):
            for k in KEYS:
                if i<len(books[k]):
                    assert model.append(k,books[k][i])==i
        base=readings(model)
        size=matrix_bytes(model.roots['a'][1])
        naive=EditableMemory.restore(model.snapshot())
        naive.append('a',good)
        appended=readings(naive)
        del naive
        v=model.version
        work=[change(model,0,good)]
        corrected=readings(model)
        denied(model,lambda:model.patch('a',0,v,extra))
        denied(model,lambda:model.patch('a',0,model.version,(1,2)))
        work.append(change(model,n//2))
        middle=readings(model)
        denied(model,lambda:model.patch('a',n//2,model.version))
        work.append(change(model,n-1))
        last=readings(model)
        snap=model.snapshot()
        assert snap['body']['slots']['a'][n//2] is None and snap['body']['slots']['a'][-1] is None
        records[name]=dict(steps=np.stack([base,appended,corrected,middle,last]).tolist(),
            work=work,snapshot=snap,matrix=size,storage=len(json.dumps(snap,sort_keys=True).encode()))
    empty=EditableMemory(params)
    empty.append('z',(1,0))
    empty.patch('z',0,1)
    assert np.all(empty.read('z')==.5)
    restored=EditableMemory.restore(empty.snapshot())
    assert restored.append('z',(1,1))==1 and restored.version==3
    save(dest,seed+'.json.gz',dict(params=params,records=records))
    print('Local revision trials',seed,len(records))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
