"""Evaluate intended edits, realized edits and storage drift separately."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,ARMS,SEEDS,read,save,digest


# Hand-labelled timeline, keyed by one-based clock tick.
COMMON={4:0,7:0,10:1,11:1,14:0,16:1,19:0,20:1}
DELAYED={**COMMON,2:0,5:1,26:1,27:0,32:0}
DIRECT={**DELAYED,18:1}
IMMEDIATE={**COMMON,1:0,3:1,6:0,9:1,13:0,17:1,21:0,24:0,25:1,30:0,31:0}


def evaluate(fit,root=ROOT/'results'):
    out={}
    for seed in SEEDS:
        doc=read(root/(str(seed)+'.json.gz'))
        assert doc['arms']==list(ARMS) and doc['seed']==seed
        for j,arm in enumerate(ARMS):
            target=[None]*4
            simulated=target.copy()
            previous=None
            events=[]
            for i,step in enumerate(doc['steps']):
                value=step['value']
                schedule=IMMEDIATE if arm=='oracle' else DIRECT if arm in ('explicit','fallback') else DELAYED
                want=i if i<4 else schedule.get(i-3)
                chosen=step['destinations'][j]
                if chosen is not None:
                    simulated[chosen]=value
                if want is not None:
                    target[want]=value
                r=step['reads'][j]
                n=min(i+1,4)
                pred=np.asarray(r['score']).sum(axis=1).argmax(axis=1).tolist()[:n]
                low=[k for k,v in enumerate(r['coverage'][:n]) if sum(v)<=1.98]
                stats=step['stats'][j]
                bad=0 if stats is None else sum(v['rank']!=n or max(v['current'],v['spill'])>1e-6
                                               for v in stats.values())
                event=dict(reason=step['decisions'][j][1],want=want,chosen=chosen,value=value,target=target[:n],sim=simulated[:n],
                    pred=pred,low=low,invalid=bad,reversedOK=pred==r['reverse'][:n] and
                    max(r['scoreGap'],r['coverGap'])<=1e-6,
                    mutated=step['before'][j]!=step['after'][j],
                    leakage=[] if previous is None else [k for k,x in enumerate(previous) if k!=chosen and x!=pred[k]])
                events.append(event)
                previous=pred
            out[str(seed)+'/'+arm]=dict(events=events,
                restored=events[-1]['pred']==events[3]['pred'],
                identical=doc['steps'][-1]['after'][j]==doc['steps'][3]['after'][j])
    return out


def score(rows,fit):
    groups={}
    checks={}
    for name,result in rows.items():
        events=result['events']
        seq=events[4:]
        g=dict(storage=sum(sum(u!=v for u,v in zip(r['pred'],r['sim'])) for r in events),
               wrong=sum(sum(u!=v for u,v in zip(r['pred'],r['target'])) for r in seq),
               damaged=[i for i,r in enumerate(seq,1) if r['pred']!=r['target']],
               lost=sum(r['want'] is not None and r['chosen'] is None for r in seq),
               stray=sum(r['want'] is None and r['chosen'] is not None for r in seq),
               misroute=sum(r['want'] is not None and r['chosen'] is not None and r['chosen']!=r['want'] for r in seq),
               wrote=sum(r['chosen'] is not None for r in seq),
               ghost=sum(r['chosen'] is None and r['mutated'] for r in events),
               collateral=sum(len(r['leakage']) for r in events),uncovered=sum(len(r['low']) for r in events),
               constraints=sum(r['invalid'] for r in events),reverse=sum(not r['reversedOK'] for r in events),
               restored=result['restored'],same=result['identical'])
        g.update(asked=sum(r['reason'].startswith('ask-') for r in seq),
                 direct=sum(r['reason']=='ask-target' for r in seq),
                 expired=sum(r['reason']=='stale' for r in seq),
                 unsafe=[i for i in (8,12,15,22,23,28,33) if seq[i-1]['chosen'] is not None])
        groups[name]=g
        checks[name]=not any(g[k] for k in ('storage','ghost','collateral','uncovered','constraints','reverse'))
        if name.split('/')[1] in (MAIN,'oracle','explicit','fallback'):
            checks[name]&=not any(g[k] for k in ('wrong','lost','stray','misroute'))
    for s in map(str,SEEDS):
        checks[s+'/contrast']=all(groups[s+'/'+a]['wrong']>groups[s+'/'+MAIN]['wrong']
                                  for a in ('silent','blind','value','global'))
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
    print('Checked live writes',doc['checks'],doc['keep'])
