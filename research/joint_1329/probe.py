"""No hidden labels enter fitting or inference."""
from pathlib import Path
import sys
from train import read,save,np,fit_model,Evidence,tasks


def fresh(lessons):
    mem=Evidence(len(lessons[0][0]))
    for row in lessons:
        mem.write(row,mem.version)
    return mem


def run(dest,seed,fit):
    models,trace=fit_model(int(seed))
    records={}
    for key,lessons,queries,_,_,_ in tasks(fit):
        first=lessons[0]
        mem=fresh([(first[0],1001)]+lessons[1:])
        stages={}
        for name in ('bad','clean','remove'):
            if name!='bad':
                prior=mem.version
                mem.write(first if name=='clean' else None,prior,0)
                state=mem.snapshot()
                try:
                    mem.write(first,prior,0)
                except ValueError:
                    assert state==mem.snapshot()
                else:
                    raise AssertionError('accepted stale update')
                if name=='clean':
                    snapshot=state
                assert 1001 not in mem.labels
            support=mem.active()
            other=fresh(support)
            assert other.labels==mem.labels and other.tables==mem.tables
            rename=lambda x:tuple(37-5*u for u in reversed(x))
            twin=fresh([(rename(x),2000-y) for x,y in support])
            predictions={}
            replay=other.infer(models,queries)
            check=twin.infer(models,[rename(x) for x in queries])
            for method,(actions,p) in mem.infer(models,queries).items():
                assert np.array_equal(replay[method][1],p)
                answers,renamed=check[method]
                assert answers==[2000-a if a>=0 else -1 for a in actions]
                assert np.allclose(p[:,:-1],renamed[:,-2::-1],atol=1e-13,rtol=0)
                assert np.allclose(p[:,-1],renamed[:,-1],atol=1e-13,rtol=0)
                predictions[method]=dict(actions=actions,p=np.rint(p*1e7).astype(int).tolist())
            stages[name]=dict(models=predictions)
        records[key]=dict(snapshot=snapshot,stages=stages)
    save(dest,seed+'.json.gz',dict(trace=trace,records=records))
    print('Trained open-label matcher',seed,trace)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
