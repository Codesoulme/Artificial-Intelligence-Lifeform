"""Score posterior calibration separately from active question value."""
from pathlib import Path
import sys
import time
from train import ROOT,SEEDS,read,save,digest,ARMS,MAIN,PROBS,scenes,matrix,pool,np


def evaluate(fit,root=ROOT/'results'):
    rows={}
    u=fit['test']
    for seed in map(str,SEEDS):
        snap=read(root/(seed+'.json.gz'))
        for size in (3,5):
            bank=matrix(pool(size),size)
            group=[]
            for scene,r in zip(scenes(u,fit,size,False),snap['records'][str(size)],strict=True):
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
                state=np.ones(4**size,bool)
                state&=bank[initial[0]]==bank[initial[0],p]
                cal={m:dict(actual=0,uniform=0,regret=0) for m in PROBS}
                for panel,record in zip(menus,r['random']['report'],strict=True):
                    prob=np.rint(bank[panel][:,state].mean(1)*1e6).astype(np.int64)
                    oracle=np.minimum(prob,1000000-prob)
                    target=bank[panel,p].astype(np.int64)*1000000
                    for m in PROBS:
                        s=np.array(record['scores'][m],dtype=np.int64)
                        cal[m]['actual']+=int(((target-s)**2).sum())
                        cal[m]['uniform']+=int(((prob-s)**2).sum())
                        cal[m]['regret']+=int(oracle.max()-oracle[abs(s-500000).argmin()])
                    state&=bank[panel[0]]==bank[panel[0],p]
                stats['cal']=cal
                stats['first']=r[MAIN]['ids'][1]
                group.append(stats)
            rows[seed+'/'+str(size)]=group
    return rows


def score(rows,fit):
    groups={}
    checks={}
    effects={}
    for k,group in rows.items():
        assert len(group)==96
        methods={}
        for mode in ARMS:
            block=[r[mode] for r in group]
            methods[mode]=dict(full=sum(r['full']['correct'] for r in block),
                local=sum(r['local']['correct'] for r in block),
                empty=sum(x==y for r in block for x,y in zip(r['counts'],r['counts'][1:])))
        cal={m:{f:sum(r['cal'][m][f] for r in group) for f in ('actual','uniform','regret')} for m in PROBS}
        groups[k]=dict(methods=methods,cal=cal)
        checks[k+'/safety']=all(not (r[m]['full']['miss'] or any(r[m][t]['wrong'] or r[m][t]['unsafe']
                    for t in ('local','full'))) for r in group for m in ARMS)
        for m in ('prior','local','one'):
            checks[k+'/estimate/'+m]=cal[MAIN]['uniform']<cal[m]['uniform']
        checks[k+'/actual']=cal[MAIN]['actual']<=cal['one']['actual']
        a=methods[MAIN]['full']
        for m in ('random','local','one','legacy'):
            checks[k+'/policy/'+m]=a>methods[m]['full']
        checks[k+'/balance']=10*a>=9*methods['balance']['full']
    for tag in ('3','5'):
        keys=[str(s)+'/'+tag for s in SEEDS]
        effects[tag]=sum(a['first']!=b['first'] for a,b in zip(*(rows[k] for k in keys)))
        def total(m,field,j):
            return sum(groups[k][field][m][j] for k in keys)
        checks[tag+'/fixedEstimate']=total(MAIN,'cal','uniform')<total('fixed','cal','uniform')
        checks[tag+'/fixedPolicy']=total(MAIN,'methods','full')>total('fixed','methods','full')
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
    print('Checked message policies',doc['keep'])
