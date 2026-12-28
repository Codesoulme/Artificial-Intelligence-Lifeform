"""Compare matrix storage and local edits at boundaries."""
from pathlib import Path
import sys
from train import (np,read,save,estimate,samples,cases,sequence,initial,storage,KEYS,
                   readings,decide,BlockMemory,METHODS)


def verify(models):
    ref=readings(models['replay'])
    for m in models.values():
        p=readings(m)
        assert np.max(abs(ref-p))<1e-10
        assert np.array_equal(decide(p),decide(ref))
        assert m.slots==models['replay'].slots and m.version==models['replay'].version
    return readings(models['blocks']).tolist()


def boundary(params):
    models={k:cls(params) for k,cls in METHODS.items()}
    for j in range(65):
        for model in models.values():
            model.append('a',(j%2,(j//2)%2))
        verify(models)
    for i in list(range(32,64))+list(range(32))+[64]:
        for model in models.values():
            model.patch('a',i,model.version)
        verify(models)
    for model in models.values():
        assert model.append('a',(0,1))==65
    verify(models)


def run(dest,seed,fit):
    params=estimate(samples(int(seed)))
    boundary(params)
    records={}
    for name,books in cases(fit):
        base=initial(params,books)
        models={k:cls.restore(base) for k,cls in METHODS.items()}
        costs={k:storage(m) for k,m in models.items()}
        seq=[verify(models)]
        scans=[]
        for i,pair in sequence(books):
            for m in models.values():
                if i==len(books['a']):
                    assert m.append('a',pair)==i
                else:
                    m.patch('a',i,m.version,pair)
            scans.append(models['blocks'].scanned)
            seq.append(verify(models))
        snap=models['blocks'].snapshot()
        assert all(m.snapshot()==snap for m in models.values())
        records[name]=dict(steps=seq,matrix=costs,scanned=scans,snapshot=snap)
    save(dest,seed+'.json.gz',dict(params=params,records=records))
    print('Checked compressed edits, empty blocks and continued appends',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
