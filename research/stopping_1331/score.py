"""Evaluate held-out stopping cost and reconstruct the pre-request state."""
from pathlib import Path
import sys
import time
from train import read,save,digest,ROOT,SEEDS,MAIN,CASES,tasks,fit_model,Evidence,predict,memory,loss


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        weights,trace=fit_model(int(seed))
        assert trace==raw['trace']
        models={'learned':weights['learned']}
        for key,lessons,pool,labels,questions,gold,_,flags in tasks(fit['test']):
            rec=raw['records'][key]
            n=rec['n']
            mem=Evidence.restore(rec['state'])
            assert mem.active()==lessons+[(pool[i],labels[i]) for i in rec['order'][:n]]
            for step in reversed(range(n+1)):
                assert predict(mem,models,questions)==rec['history'][step]
                if step:
                    mem.write(None,mem.version,15+step)
            fresh=memory(lessons)
            assert mem.active()==lessons and mem.labels==fresh.labels and mem.tables==fresh.tables
            acts=[v['actions'] for v in rec['history']]
            best=min(range(5),key=lambda j:loss(acts[j],gold)+j)
            rows[seed+'/'+key]=dict(gold=gold,flag=flags[16:],actions=acts,n=n,best=best)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,row in rows.items():
        seed,case,_=key.split('/')
        g=groups.setdefault(seed+'/'+case,{})
        stops={str(i):i for i in range(5)}
        stops.update(adaptive=row['n'],oracle=row['best'])
        for name,n in stops.items():
            z=g.setdefault(name,dict(n=0,correct=0,wrong=0,defer=0,cost=0,total=0,
                asks=0,hist=[0]*5,flag=0,flag_error=0,repair=0,damage=0))
            z['hist'][n]+=1
            z['asks']+=n
            z['total']+=n
            for a,y,f,old in zip(row['actions'][n],row['gold'],row['flag'],row['actions'][0]):
                z['n']+=1
                z['flag']+=f
                z['damage']+=int(old==y and a!=y)
                z['repair']+=int(old!=y and a==y)
                if a==y:
                    z['correct']+=1
                elif a<0:
                    z['defer']+=1
                    z['cost']+=1
                    z['total']+=1
                else:
                    z['wrong']+=1
                    z['flag_error']+=f
                    z['cost']+=4
                    z['total']+=4
    for s in map(str,SEEDS):
        for c in CASES:
            k=s+'/'+c
            g=groups[k]
            z=g[MAIN]
            checks[k+'/error']=20*z['wrong']<=z['n']
            for field in ('total','damage'):
                checks[k+'/'+field]=z[field]<=g['2'][field]
        def overall(method):
            return sum(groups[s+'/'+c][method]['total'] for c in CASES)
        checks[s+'/fixed']=overall(MAIN)<min(overall(str(i)) for i in range(5))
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
    print('Checked response transfer',doc['keep'])
