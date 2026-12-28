"""Evaluate intended edits, realized edits and storage drift separately."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,ARMS,SEEDS,read,save,digest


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
                value=step['values'][j]
                turn=int(seed==283000)
                want=ideal=None
                if i<4:
                    want=i
                    ideal=i^turn if i<2 else (i+turn)%4
                elif 4<=i<16 or i>=31:
                    q=i-4 if i<16 else i-19
                    # Hand-labelled directions in the absence of the initial teaching fault.
                    want=2+([1,0,0,1,1,0,0,1,1,0,0,1,1,0,1][q]^turn)
                    op=fit[str(seed)]['stream'][q]
                    base={'set':0,'other':target[5-want],'self':target[want]}[op['method']]
                    ideal=(base+op['n'])%4
                chosen=step['destinations'][j]
                if chosen is not None:
                    simulated[chosen]=value
                if want is not None:
                    target[want]=ideal
                r=step['reads'][j]
                n=min(i+1,4)
                pred=np.asarray(r['score']).sum(axis=1).argmax(axis=1).tolist()[:n]
                low=[k for k,v in enumerate(r['coverage'][:n]) if sum(v)<=1.98]
                stats=step['stats'][j]
                bad=0 if stats is None else sum(v['rank']!=n or max(v['current'],v['spill'])>1e-6
                                               for v in stats.values())
                event=dict(want=want,ideal=ideal,chosen=chosen,value=value,target=target[:n],sim=simulated[:n],
                    pred=pred,low=low,invalid=bad,reversedOK=pred==r['reverse'][:n] and
                    max(r['scoreGap'],r['coverGap'])<=1e-6,
                    mutated=step['before'][j]!=step['after'][j],
                    leakage=[] if previous is None else [k for k,x in enumerate(previous) if k!=chosen and x!=pred[k]])
                events.append(event)
                previous=pred
            out[str(seed)+'/'+arm]=dict(events=events,trace=doc['traces'][j])
    return out


def score(rows,fit):
    groups={}
    checks={}
    for name,result in rows.items():
        seq=result['events']
        window=seq[17:31]
        def diff(e):
            return sum(x!=y for x,y in zip(e['pred'][2:],e['target'][2:]))
        g=dict(storage=sum(sum(x!=y for x,y in zip(r['pred'],r['sim'])) for r in seq),
               ghost=sum(r['chosen'] is None and r['mutated'] for r in seq),
               collateral=sum(len(r['leakage']) for r in seq),uncovered=sum(len(r['low']) for r in seq),
               constraints=sum(r['invalid'] for r in seq),reverse=sum(not r['reversedOK'] for r in seq),
               feedback=sum(r['pred'][:2]!=r['target'][:2] for r in seq[16:]),
               before=diff(seq[16]),after=diff(seq[30]),later=sum(map(diff,seq[31:])),
               writes=sum(r['chosen'] is not None for r in window),
               transient=sum(map(diff,window)),
               disturbed=sum(r['pred'][seq[15]['want']]!=seq[15]['ideal'] for r in window),
               used=len(result['trace']['used']) if result['trace'] else None)
        groups[name]=g
        checks[name]=not any(g[k] for k in ('storage','ghost','collateral','uncovered','constraints','reverse','feedback'))
        if '/slice' in name or '/full' in name:
            checks[name]&=not (g['after'] or g['later'])
        if '/slice' in name:
            checks[name]&=g['used']<12 and g['writes']==g['before'] and g['disturbed']==0
    for seed in map(str,SEEDS):
        at=lambda a:[groups[seed+'/'+a+str(i)] for i in (0,1)]
        checks[seed+'/contrast']=all(any(r['after'] for r in at(a)) for a in ('teach','affected'))
        checks[seed+'/cost']=sum(r['writes'] for r in at('slice'))<sum(r['writes'] for r in at('full'))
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
