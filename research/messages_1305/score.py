"""Causal controls: distinguish lack of evidence from disagreement between explanations."""
from pathlib import Path
import time
import sys
from train import read,save,digest,ROOT,SEEDS,MAIN,METHODS,objects


def repairs(p):
    if len(set(p))==len(p):
        return [p]
    candidates=[]
    for i in range(len(p)):
        for v in set(range(len(p)))-set(p):
            t=p.copy()
            t[i]=v
            if len(set(t))==len(t):
                candidates.append(t)
    return candidates


def decide(v):
    for i in (0,1):
        if .9<=v[i]<=1.1 and v[1-i]<=.1:
            return i
    return None


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))['rows']
        for key,rec in data.items():
            w,j,f=map(int,key.split('/'))
            task=fit[str(w)][j]
            options=repairs(task['maps'][f])
            for tag in ('mem','mixed'):
                mem=dict(zip(task['codes'],task[tag]))
                tests=[]
                for i,x in enumerate(task['order'][0]):
                    def value(p):
                        return mem.get(sum(1<<b for a,b in enumerate(p) if x>>a&1),-3)
                    gold=value(task['p'])
                    values={value(p) for p in options}
                    ref=next(iter(values)) if len(values)==1 and min(values)>=0 else None
                    choices={m:decide(rec['mass'][tag][m][i]) for m in METHODS}
                    tests.append(dict(want=gold,ref=ref,choices=choices))
                tests[0]['gaps']=rec['gaps']
                rows[f'{seed}/{w}/{tag}/{f}/{j}']=tests
    return rows


def score(rows,fit):
    g={}
    checks={}
    for seed in map(str,SEEDS):
        for w,tasks in fit.items():
            for tag in ('mem','mixed'):
                for f in range(3):
                    key=f'{seed}/{w}/{tag}/{f}'
                    tests=[x for j in range(len(tasks)) for x in rows[key+'/'+str(j)]]
                    panel={}
                    for m in METHODS+('enum',):
                        z=dict.fromkeys(['correct','wrong','defer','over','new','missing','conflict','covered','oldWrong'],0)
                        for r in tests:
                            p=r['ref'] if m=='enum' else r['choices'][m]
                            y=r['want']
                            z['defer' if p is None else 'correct' if p==y else 'wrong']+=1
                            z['over']+=int(r['ref'] is None and p is not None)
                            z['covered']+=int(p==y and r['ref'] is not None)
                            if p is not None and p!=y:
                                z[{-3:'new',-2:'conflict',-1:'missing'}.get(y,'oldWrong')]+=1
                        panel[m]=z
                    gaps=[r['gaps'] for r in tests if 'gaps' in r]
                    panel['maxGap']={m:[max(r[m][k] for r in gaps) for k in range(2)] for m in gaps[0]}
                    checks[key+'/order']=all(v[0]<=1e-9 for v in panel['maxGap'].values())
                    checks[key+'/extra']=panel['maxGap'][MAIN][1]<=1e-9
                    g[key]=panel
                    if f<2:
                        a=panel[MAIN]
                        checks[key]=not (a['wrong'] or a['over']) and 100*a['covered']>=95*panel['enum']['correct']
                        if w=='8' and tag=='mem' and f==1:
                            checks[key+'/gain']=a['correct']>442
    return dict(groups=g,checks=checks,keep=all(checks.values()))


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
