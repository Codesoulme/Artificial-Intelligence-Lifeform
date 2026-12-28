"""Compute decision errors, full-information ambiguity and explicit counterexamples."""
from pathlib import Path
import sys
import time
from train import ROOT,MAIN,TASKS,RULES,POOLS,read,digest,save,archive


def ambiguity(columns,classes,keys):
    report=[]
    for group in classes:
        seq={}
        for i in group:
            seq.setdefault(columns[i],[]).append(i)
        witness=None
        if len(seq)>1:
            a,b=list(seq)[:2]
            j=next(k for k in range(len(keys)) if a[k]!=b[k])
            witness=dict(key=keys[j],rules=[RULES[seq[a][0]],RULES[seq[b][0]]],outputs=[a[j],b[j]])
        report.append(dict(members=group,distinct=len(seq),witness=witness))
    return report


def evaluate(fit):
    data=archive('query_1274','decisions.json.gz')
    result={}
    for path,spec in fit.items():
        n,cue,source=path.split('/')
        keys=sorted(k for k,r in data.items() if r['cue']==cue)
        assert len(keys)==1008
        columns=[tuple(data[k][n]['votes'][r] for k in keys) for r in RULES]
        row=result[path]=dict(classes=ambiguity(columns,spec['classes'],keys))
        for task in TASKS:
            variants=row[task]={}
            for mode,run in spec[task].items():
                kept=run['kept']
                wrong=[]
                false=[]
                unresolved=[]
                for j,key in enumerate(keys):
                    values={columns[i][j] for i in kept}
                    if len(values)!=1:
                        unresolved.append(key)
                        y=None
                    else:
                        y=values.pop()
                    if y!=data[key]['truth'][task]:
                        wrong.append(key)
                        if y is not None:
                            false.append(key)
                variants[mode]=dict(wrong=wrong,false=false,unresolved=unresolved)
    return result


def score(rows,fit):
    groups={}
    classes={}
    checks={}
    for path,spec in fit.items():
        n,cue,source=path.split('/')
        partitions=rows[path]['classes']
        classes[path]=dict(groups=len(partitions),split=sum(x['distinct']>1 for x in partitions),
                           refined=sum(x['distinct'] for x in partitions))
        for task in TASKS:
            for mode,run in spec[task].items():
                name=path+'/'+task+'/'+mode
                z=rows[path][task][mode]
                a=groups[name]=dict(n=run['n'],kept=len(run['kept']),same=run['kept']==spec[task]['full']['kept'])
                for tag,errors in z.items():
                    a[tag]=len(errors)
                    a[tag+'New']=sum(int(k[-2:])>=6 for k in errors)
                if mode!='full':
                    layouts=[q[0]+POOLS[source][0]>=216 for batch in run['steps'] for q in batch['queries']]
                    a.update(aligned=sum(layouts),rounds=len(run['steps']),
                             switch=next((i+1 for i,x in enumerate(layouts) if x!=layouts[0]),None))
                if source=='both' and mode!='fixed':
                    checks[name]=a['same'] and a['wrong']==a['unresolved']==0 and a.get('rounds',0)<=8
    for n in MAIN:
        for cue in ('34','35'):
            def misses(source,mode):
                return sum(groups[f'{n}/{cue}/{source}/{t}/{mode}']['wrong'] for t in TASKS)
            checks[n+'/'+cue]=misses('both','active')<min(misses('shift','active'),misses('both','fixed'))
    return dict(groups=groups,classes=classes,checks=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model)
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
    print('Checked coverage',doc['keep'],[k for k,v in doc['checks'].items() if not v])
