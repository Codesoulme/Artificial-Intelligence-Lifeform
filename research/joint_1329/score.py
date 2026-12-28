"""Score the same tasks with multiple candidate families."""
from pathlib import Path
from itertools import combinations
import sys
import time
from train import read,save,digest,ROOT,SEEDS,MAIN,STAGES,CASES,tasks,fit_model,Evidence,np


def baselines(lessons,queries):
    def predict(injective):
        for size in range(1,5):
            options=[]
            for cols in combinations(range(len(queries[0])),size):
                table={}
                for x,y in lessons:
                    key=tuple(x[j] for j in cols)
                    if table.setdefault(key,y)!=y:
                        break
                else:
                    if not injective or len(table)==len(set(table.values())):
                        options.append([table.get(tuple(q[j] for j in cols),-1) for q in queries])
            if options:
                return [v[0] if len(set(v))==1 else -1 for v in zip(*options)]
        return [-1]*len(queries)
    near=[]
    for q in queries:
        distances=[sum(i!=j for i,j in zip(x,q)) for x,y in lessons]
        choices={y for (_,y),d in zip(lessons,distances) if d==min(distances)}
        near.append(choices.pop() if len(choices)==1 else -1)
    return dict(silent=[-1]*len(queries),nearest=near,bijective=predict(True),function=predict(False))


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))
        models,trace=fit_model(int(seed))
        assert trace==data['trace']
        for key,lessons,queries,gold,keys,flags in tasks(fit):
            record=data['records'][key]
            mem=Evidence.restore(record['snapshot'])
            assert mem.active()==lessons
            for stage in STAGES:
                if stage=='remove':
                    mem.write(None,mem.version,0)
                active=[(lessons[0][0],1001)]+lessons[1:] if stage=='bad' else mem.active()
                z=record['stages'][stage]
                vocab={y for x,y in active}
                methods=baselines(active,queries)
                if stage!='bad':
                    check=mem.infer(models,queries)
                for name in models:
                    result=z['models'][name]
                    if stage!='bad':
                        acts,p=check[name]
                        assert acts==result['actions'] and result['p']==np.rint(p*1e7).astype(int).tolist()
                    assert all(a<0 or a in vocab for a in result['actions'])
                    methods[name]=result['actions']
                seen=set(keys[int(stage=='remove'):len(lessons)])
                rows[f'{seed}/{key}/{stage}']=dict(gold=gold,known=[y in vocab for y in gold],
                    covered=[k in seen for k in keys[len(lessons):]],flag=flags,methods=methods)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,row in rows.items():
        seed,case,task,stage=key.split('/')
        g=groups.setdefault('/'.join((seed,case,stage)),{})
        for m,values in row['methods'].items():
            z=g.setdefault(m,dict(n=0,known=0,correct=0,wrong=0,missing_error=0,defer=0,cost=0,
                                 covered=0,covered_ok=0,covered_error=0,flag=0,flag_ok=0,flag_error=0))
            for p,y,known,seen,f in zip(values,row['gold'],row['known'],row['covered'],row['flag']):
                z['n']+=1
                z['known']+=known
                z['covered']+=seen
                z['flag']+=f
                if p==y:
                    z['correct']+=1
                    z['covered_ok']+=seen
                    z['flag_ok']+=f
                elif p<0:
                    z['defer']+=1
                    z['cost']+=1
                else:
                    z['wrong']+=1
                    z['covered_error']+=seen
                    z['flag_error']+=f
                    z['missing_error']+=not known
                    z['cost']+=4
    for seed in map(str,SEEDS):
        for case in CASES:
            k=seed+'/'+case
            g=groups[k+'/clean']
            z=g[MAIN]
            bound=1 if case in ('override','broken') else 3
            checks[k+'/acc']=5*z['covered_ok']>=bound*z['covered']>0
            checks[k+'/error']=20*z['wrong']<=z['n']
            checks[k+'/cost']=z['cost']<g['silent']['cost'] and z['cost']<=g['function']['cost']
        def total(method):
            return sum(groups[f'{seed}/{c}/clean'][method]['cost'] for c in CASES)
        checks[seed+'/improved']=total(MAIN)<min(total('uniform'),total('six'))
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
