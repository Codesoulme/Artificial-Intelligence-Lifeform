"""Count cumulative cost and decisions directly corrected on new objects."""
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
        for key,support,qs,gold in tasks(fit):
            rec=raw['records'][key]
            mem=Evidence.restore(rec['state'])
            anchors={x[:3]:y for x,y in support[:24]}
            for stage in ('full','short'):
                current=support
                if stage=='short':
                    for i in range(59,55,-1):
                        mem.write(None,mem.version,i)
                    current=support[:-4]
                assert mem.active()==current and mem.tables==memory(current).tables
                assert infer(mem,models,qs)==rec[stage]
                methods={m:rec[stage][m]['actions'] for m in ARMS}
                rows[seed+'/'+key+'/'+stage]=dict(gold=gold,methods=methods,
                    change=[anchors[q[:3]]!=y for q,y in zip(qs,gold)])
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,row in rows.items():
        seed,case,task,stage=key.split('/')
        g=groups.setdefault('/'.join((seed,case,stage)),{})
        for name,answers in row['methods'].items():
            z=g.setdefault(name,dict(n=0,correct=0,wrong=0,defer=0,cost=0,change=0,
               changed_ok=0,changed_error=0,fix=0,decline=0,damage=0,new_error=0))
            for a,y,f,old in zip(answers,row['gold'],row['change'],row['methods']['original']):
                z['n']+=1
                z['change']+=f
                z['damage']+=int(old==y and a!=y)
                wrong=old>=0 and old!=y
                if a==y:
                    z['correct']+=1
                    z['changed_ok']+=f
                    z['fix']+=wrong
                elif a<0:
                    z['defer']+=1
                    z['decline']+=wrong
                    z['cost']+=1
                else:
                    z['wrong']+=1
                    z['changed_error']+=f
                    z['new_error']+=not wrong
                    z['cost']+=4
    for s in map(str,SEEDS):
        for c in CASES:
            k=s+'/'+c
            g=groups[k+'/full']
            z=g[MAIN]
            checks[k+'/error']=20*z['wrong']<=z['n']
            if c in ('cycle','merged'):
                checks[k+'/transfer']=5*z['changed_ok']>=3*z['change']>0
                checks[k+'/cost']=z['cost']<min(g[m]['cost'] for m in ('independent','original'))
                checks[k+'/fix']=z['fix']>0
            if c=='stable':
                checks[k+'/all']=z['n']==z['correct']
            if c=='private':
                checks[k+'/retain']=50*(z['cost']-g['independent']['cost'])<=z['n']
            if c=='hybrid':
                checks[k+'/cost']=z['cost']<min(g[m]['cost'] for m in ('independent','forced'))
        def overall(method):
            return sum(groups[s+'/'+c+'/full'][method]['cost'] for c in CASES)
        checks[s+'/all']=all(overall(MAIN)<overall(m) for m in ARMS if m!=MAIN)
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
