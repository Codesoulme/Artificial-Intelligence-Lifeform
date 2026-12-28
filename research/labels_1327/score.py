"""Compare copying, nearest support and exact projection consistency."""
from pathlib import Path
from itertools import combinations
import sys
import time
from train import read,save,digest,ROOT,SEEDS,MAIN,STAGES,CASES,tasks,fit_model,Evidence,np


def baselines(lessons,queries):
    lookup=dict(lessons)
    projections=[]
    for size in (1,2):
        for cols in combinations(range(len(queries[0])),size):
            table={tuple(x[j] for j in cols):y for x,y in lessons}
            reverse={y:tuple(x[j] for j in cols) for x,y in lessons}
            if all(table[tuple(x[j] for j in cols)]==y and
                   reverse[y]==tuple(x[j] for j in cols) for x,y in lessons):
                projections.append((cols,table))
    near=[]
    logic=[]
    for q in queries:
        distances=[sum(i!=j for i,j in zip(x,q)) for x,y in lessons]
        choices={y for (_,y),d in zip(lessons,distances) if d==min(distances)}
        near.append(choices.pop() if len(choices)==1 else -1)
        labels={table.get(tuple(q[j] for j in cols),-1) for cols,table in projections}
        logic.append(labels.pop() if len(labels)==1 else -1)
    return dict(exact=[lookup.get(q,-1) for q in queries],nearest=near,logic=logic)


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))
        params,trace=fit_model(int(seed))
        assert trace==data['trace']
        for key,lessons,queries,gold in tasks(fit):
            record=data['records'][key]
            mem=Evidence.restore(record['snapshot'])
            assert mem.active()==lessons
            for stage in STAGES:
                if stage=='remove':
                    mem.write(None,mem.version,0)
                active=[(lessons[0][0],1001)]+lessons[1:] if stage=='bad' else mem.active()
                z=record['stages'][stage]
                if stage!='bad':
                    acts,p=mem.infer(params,queries)
                    assert acts==z['actions'] and z['p']==np.rint(p*1e7).astype(int).tolist()
                vocab={y for x,y in active}
                assert all(a<0 or a in vocab for a in z['actions'])
                methods=baselines(active,queries)
                methods[MAIN]=z['actions']
                rows[f'{seed}/{key}/{stage}']=dict(gold=gold,known=[y in vocab for y in gold],methods=methods)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,row in rows.items():
        seed,case,task,stage=key.split('/')
        g=groups.setdefault('/'.join((seed,case,stage)),{})
        for m,values in row['methods'].items():
            z=g.setdefault(m,dict(n=0,known=0,correct=0,wrong=0,missing_error=0,defer=0,cost=0))
            for p,y,known in zip(values,row['gold'],row['known']):
                z['n']+=1
                z['known']+=known
                if p==y:
                    z['correct']+=1
                elif p<0:
                    z['defer']+=1
                    z['cost']+=1
                else:
                    z['wrong']+=1
                    z['missing_error']+=not known
                    z['cost']+=4
    for seed in map(str,SEEDS):
        for case in CASES:
            k=seed+'/'+case
            g=groups[k+'/clean']
            z=g[MAIN]
            checks[k+'/acc']=10*z['correct']>=(5 if case=='higher' else 7)*z['known']
            checks[k+'/error']=20*z['wrong']<=z['n']
            if case!='higher':
                checks[k+'/cost']=z['cost']<min(g[m]['cost'] for m in ('nearest','exact'))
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
