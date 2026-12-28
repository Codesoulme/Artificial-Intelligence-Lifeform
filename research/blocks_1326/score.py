"""Recovery and a separately archived single-core timing comparison."""
from pathlib import Path
import sys
import time
from train import (np,read,save,digest,ROOT,SEEDS,MAIN,KEYS,decide,readings,cases,
                   initial,flip,METHODS)


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['records']
        for name,books in cases(fit):
            raw=data[name]
            snapshot=raw['snapshot']
            models={k:cls.restore(snapshot) for k,cls in METHODS.items()}
            steps=list(raw['steps'])
            for m in models.values():
                assert m.snapshot()==snapshot
                assert np.max(abs(readings(m)-steps[-1]))<1e-10
                m.patch('a',1,m.version,flip(books['a'][1]))
            tail=readings(models['blocks'])
            for m in models.values():
                assert np.max(abs(readings(m)-tail))<1e-10
                assert np.array_equal(decide(readings(m)),decide(tail))
            steps.append(tail.tolist())
            rows[seed+'/'+name]=dict(p=steps,actions=decide(np.array(steps)).tolist(),
                matrix=raw['matrix'],scanned=max([models['blocks'].scanned]+raw['scanned']))
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for name,r in rows.items():
        seed,n,mode=name.split('/')
        groups[name]=dict(matrix=r['matrix'],scanned=r['scanned'])
        checks[name+'/scan']=r['scanned']<=32
        if int(n)>=512:
            checks[name+'/space']=16*r['matrix']['blocks']<=r['matrix']['tree']
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


def benchmark(fit,root):
    params=read(root/'282000.json.gz')['params']
    result={}
    for name,books in cases(fit):
        n=len(books['a'])
        if n not in (64,512,2048) or not name.endswith('own'):
            continue
        snap=initial(params,books)
        edits=[((j*73+19)%n,flip(books['a'][(j*73+19)%n])) for j in range(24)]
        logs=result[str(n)]={k:[] for k in METHODS}
        for r in (-1,0,1,2):
            seq=list(METHODS)
            seq=seq[r:]+seq[:r]
            checks=[]
            for k in seq:
                start=time.perf_counter_ns()
                model=METHODS[k].restore(snap)
                mid=time.perf_counter_ns()
                for i,x in edits:
                    model.patch('a',i,model.version,x)
                end=time.perf_counter_ns()
                if r>=0:
                    logs[k].append([mid-start,end-mid])
                checks.append(readings(model))
                del model
            assert all(np.max(abs(p-checks[0]))<1e-10 and np.array_equal(decide(p),decide(checks[0])) for p in checks)
    return result


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration,benchmark=benchmark(model,Path(sys.argv[2]))))
    print('Checked response transfer',doc['keep'])
