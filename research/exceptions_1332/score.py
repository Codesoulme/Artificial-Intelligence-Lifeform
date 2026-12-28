"""Evaluate condition-specific risk after matched feedback."""
from pathlib import Path
import sys
import time
from train import read,save,digest,ROOT,SEEDS,MAIN,CASES,tasks,fit_model,Evidence,infer,memory,ARMS


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        raw=read(root/(seed+'.json.gz'))
        weights,trace=fit_model(int(seed))
        assert trace==raw['trace']
        models={'learned':weights['learned']}
        for key,lessons,pool,labels,qs,gold,_,flags in tasks(fit):
            rec=raw['records'][key]
            mem=Evidence.restore(rec['state'])
            order=rec['order']
            assert mem.active()==lessons+[(pool[i],labels[i]) for i in order]
            assert infer(mem,models,qs)==rec['after']
            for i in reversed(range(len(order))):
                mem.write(None,mem.version,16+i)
            assert mem.tables==memory(lessons).tables and mem.active()==lessons
            assert infer(mem,models,qs)==rec['before']
            for stage in ('after','before'):
                methods={m:rec[stage][m]['actions'] for m in ARMS}
                rows[seed+'/'+key+'/'+stage]=dict(gold=gold,flag=flags[16:],
                    methods=methods,asks=len(order) if stage=='after' else 0)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,row in rows.items():
        seed,case,task,stage=key.split('/')
        g=groups.setdefault('/'.join((seed,case,stage)),{})
        for name,answers in row['methods'].items():
            z=g.setdefault(name,dict(n=0,correct=0,wrong=0,defer=0,cost=0,total=0,
                asks=0,flag=0,flag_ok=0,flag_error=0,repair=0,damage=0))
            z['asks']+=row['asks']
            z['total']+=row['asks']
            for a,y,f,old in zip(answers,row['gold'],row['flag'],row['methods']['original']):
                z['n']+=1
                z['flag']+=f
                z['damage']+=int(old==y and a!=y)
                z['repair']+=int(old!=y and a==y)
                if a==y:
                    z['correct']+=1
                    z['flag_ok']+=f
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
            g=groups[k+'/after']
            z=g[MAIN]
            old=g['original']
            checks[k+'/error']=20*z['wrong']<=z['n']
            if c=='override':
                checks[k+'/cost']=all(z['total']<g[m]['total'] for m in ARMS if m!=MAIN)
                checks[k+'/correct']=z['correct']>=old['correct']
                checks[k+'/flag']=z['flag_error']<=old['flag_error']
            else:
                checks[k+'/retain']=50*(z['total']-old['total'])<=z['n']
        def overall(method):
            return sum(groups[s+'/'+c+'/after'][method]['total'] for c in CASES)
        checks[s+'/all']=overall(MAIN)<overall('original')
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
