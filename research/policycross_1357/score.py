"""Paired environment metrics and additive sum of squares decomposition."""
from pathlib import Path
import sys
import time
from train import ROOT,SEEDS,read,save,digest,ARMS,MAIN,batches,matrix,pool,np


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        snap=read(root/(seed+'.json.gz'))
        for key,size,stream in batches(fit,seed):
            bank=matrix(pool(size),size)
            group=[]
            for scene,r in zip(stream,snap['records'][key],strict=True):
                p,initial,menus,tests=scene
                truth=matrix(tests,size)
                stats={}
                for mode in ARMS:
                    arm=r[mode]
                    assert arm['ids']==initial+[a[z['chosen']] for a,z in zip(menus,arm['report'],strict=True)]
                    state=np.ones(4**size,bool)
                    counts=[]
                    known=[]
                    for i,y in zip(arm['ids'],arm['ys'],strict=True):
                        state&=bank[i]==y
                        assert state[p]
                        counts.append(int(state.sum()))
                        known.append(int((truth[:,state]==truth[:,p,None]).all(1).sum()))
                    certain=(truth[:,state]==truth[:,p,None]).all(1).tolist()
                    def result(k):
                        a=arm[k]
                        return dict(correct=sum(x==int(y) for x,y in zip(a,truth[:,p],strict=True)),
                            wrong=sum(x is not None and x!=int(y) for x,y in zip(a,truth[:,p])),
                            unsafe=sum(x is not None and not v for x,v in zip(a,certain)),
                            miss=sum(x is None and v for x,v in zip(a,certain)))
                    stats[mode]=dict(full=result('full'),local=result('local'),counts=counts,known=known)
                stats['different']=[a!=b for a,b in zip(r['A']['ids'][1:],r['B']['ids'][1:])]
                group.append(stats)
            rows[key]=group
    return rows


def score(rows,fit):
    groups={}
    checks={}
    effects={}
    for k,group in rows.items():
        assert len(group)==24
        methods={}
        for mode in ARMS:
            data=[r[mode] for r in group]
            methods[mode]=dict(right=sum(d['full']['correct'] for d in data),
                local=sum(d['local']['correct'] for d in data),
                empty=sum(a==b for d in data for a,b in zip(d['counts'],d['counts'][1:])),
                remaining=sum(d['counts'][-1] for d in data))
        def empty(row,m):
            z=row[m]['counts']
            return sum(x==y for x,y in zip(z,z[1:]))
        contrasts=[(empty(r,'A')-empty(r,'B'),r['A']['full']['correct']-r['B']['full']['correct']) for r in group]
        groups[k]=dict(methods=methods,disagree=list(map(sum,zip(*(row['different'] for row in group)))),
                       uneven=sum(x!=0 for x,y in contrasts),opposite=sum(x*y>0 for x,y in contrasts))
        checks[k+'/safety']=all(not (r[m]['full']['miss'] or any(r[m][t]['wrong'] or r[m][t]['unsafe']
                                      for t in ('local','full'))) for r in group for m in ARMS)
    for size in ('3','5'):
        block=[groups[size+'/'+str(u)]['methods'] for u in fit['seeds']]
        totals={m:sum(r[m]['right'] for r in block) for m in ARMS}
        wins={}
        for m in 'AB':
            wins[m]=sum(d[m]['right']>d['random']['right'] for d in block)
            for other in ('blind'+m,'random','rare','exclude'):
                checks[size+'/'+m+'/'+other]=totals[m]>totals[other]
            checks[size+'/'+m+'/balance']=10*totals[m]>=9*totals['balance']
            checks[size+'/'+m+'/wins']=wins[m]>=7
        a=np.array([[v[m]['right'] for m in 'AB'] for v in block],dtype=np.int64)
        # Store 16 times the sums of squares, so they are exact integers.
        total=int(16*(a*a).sum()-a.sum()**2)
        model=int(2*(a.sum(0)**2).sum()-a.sum()**2)
        env=int(8*(a.sum(1)**2).sum()-a.sum()**2)
        effects[size]=dict(totals=totals,wins=wins,total=total,model=model,environment=env,
                           interaction=total-model-env)
    return dict(groups=groups,effects=effects,checks=checks,keep=all(checks.values()))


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
        save(root,'score-time.json',dict(ns=duration))
    print('Checked matched query policies',doc['keep'])
