"""Score locked question policies on held-back episodes and new queries."""
from pathlib import Path
from collections import Counter,defaultdict
import sys
import time
from train import ROOT,read,save,digest,MAIN,TASKS,MODES,RULES,parameters,stream,predictions,gold
from learner import resolve


def evaluate(fit):
    params={n:parameters(n) for n in MAIN}
    rows={}
    for key,q,pool,items,bank in stream(True):
        cue=str(q[2])
        row=rows[key]=dict(cue=cue,truth={task:gold(q,items,bank,task) for task in TASKS})
        for n in MAIN:
            states=fit[n][cue]['states']
            votes=dict(zip(RULES,predictions(q,pool,params[n],RULES),strict=True))
            r=row[n]=dict(votes=votes)
            for task in TASKS:
                r[task]={}
                for mode in MODES:
                    kept=states[task][mode]['kept']
                    r[task][mode]=list(resolve([votes[x] for x in kept]))
    assert len(rows)==2016
    return rows


def score(rows,fit):
    groups=defaultdict(Counter)
    compatible={(n,cue,t):set(fit[n][cue]['small']['rules']) for n in MAIN for cue in ('34','35') for t in TASKS}
    for k,row in rows.items():
        layout,j,t,index=k.split('-')
        cue=row['cue']
        kind='extra' if int(index)>=6 else 'old'
        for n in MAIN:
            for task,y in row['truth'].items():
                r=row[n]
                compatible[n,cue,task].intersection_update(x for x,v in r['votes'].items() if v==y)
                for mode,(a,ok) in r[task].items():
                    z=Counter(n=1,answerable=int(y is not None),wrong=int(a!=y),false=int(a is not None and a!=y),
                              unresolved=int(not ok),unsafe=int(not ok and a is not None))
                    for group in ('all',kind,layout,layout+'-'+kind):
                        groups['/'.join([n,cue,task,mode,group])].update(z)
    counts={}
    checks={}
    questions=defaultdict(list)
    for _,q,_,items,bank in stream(False):
        questions[str(q[2])].append([gold(q,items,bank,task) for task in TASKS])
    for n in MAIN:
        for cue in ('34','35'):
            key=n+'/'+cue
            spec=fit[n][cue]
            p=spec['small']
            success=[]
            for i,(votes,targets) in enumerate(zip(p['matrix'],questions[cue],strict=True)):
                def works(t,y):
                    survivors={x for x,a in zip(p['rules'],votes,strict=True) if a==y}
                    return bool(survivors) and survivors<=compatible[n,cue,t]
                if all(works(t,y) for t,y in zip(TASKS,targets,strict=True)):
                    success.append(i)
            counts[key]=dict(n=len(questions[cue]),success=success)
            def metric(mode,field):
                return sum(groups[f'{key}/{task}/{mode}/all'][field] for task in TASKS)
            checks[key]=(all(spec['states'][t]['active']['asked']==p['index'] and
                             spec['states'][t]['active']['kept'] for t in TASKS)
                and metric('active','n')==3024 and metric('active','wrong')==metric('active','unresolved')==0
                and metric('first','wrong')>0 and metric('none','wrong')>0 and metric('none','unsafe')==0)
    return dict(groups={k:dict(v) for k,v in groups.items()},uniform=counts,checks=checks,keep=all(checks.values()))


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
    print('Verified active inquiry',doc['checks'],doc['keep'])
