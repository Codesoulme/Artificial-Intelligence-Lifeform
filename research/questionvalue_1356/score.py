"""Compare matched information budgets and two final readouts."""
from pathlib import Path
import sys
import time
from train import ROOT,SEEDS,read,save,digest,ARMS,MAIN,scenes,matrix,pool,np


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed,u in zip(map(str,SEEDS),fit['seeds']):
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
                group.append(stats)
            rows[seed+'/'+str(size)]=group
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for k,group in rows.items():
        assert len(group)==96
        methods={}
        for mode in ARMS:
            block=[row[mode] for row in group]
            info=[v['counts'] for v in block]
            numbers={m:{j:sum(a[m][j] for a in block) for j in block[0][m]} for m in ('full','local')}
            paired=[v[MAIN]['full']['correct']-v[mode]['full']['correct'] for v in group]
            methods[mode]=dict(**numbers,empty=sum(sum(u==v for u,v in zip(t,t[1:])) for t in info),
                final=sum(z[-1] for z in info),unique=sum(z[-1]==1 for z in info),
                curve=[sum(col) for col in zip(*(a['known'] for a in block))],
                wins=sum(x>0 for x in paired),losses=sum(x<0 for x in paired))
        groups[k]=methods
        checks[k+'/safety']=all(not (v['full']['miss']+v['full']['wrong']+v['full']['unsafe']+
            v['local']['wrong']+v['local']['unsafe']) for v in methods.values())
        a=methods[MAIN]['full']['correct']
        for m in ('blind','random','rare','exclude'):
            checks[k+'/'+m]=a>methods[m]['full']['correct']
        checks[k+'/balance']=10*a>=9*methods['balance']['full']['correct']
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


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
    print('Checked learned query policy',doc['keep'])
