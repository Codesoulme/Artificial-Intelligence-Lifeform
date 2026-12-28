"""Separate retrieval, behavior change, transfer and unrelated damage."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,CELLS,METHODS,SEEDS,read,save,digest

BASE=[0,1,1,0,0,1,1,0,1,0,0,1,0,1,0,1,1,0,0,0,1,0,1,1,0,1,0,1,1,0,0,1]
FAMILIES=({1,8,30},{2,9,26})


def evaluate(fit,root=ROOT/'results'):
    out={}
    for turn,seed in enumerate(map(str,SEEDS)):
        doc=read(root/(seed+'.json.gz'))
        assert doc['seed']==int(seed)
        for index,(start,lesson) in enumerate(CELLS):
            batch=doc['groups'][index//8]
            j=index%8
            assert batch['cells'][j]==[list(start),list(lesson)]
            target=[None]*4
            simulated=target.copy()
            previous=None
            events=[]
            for i,step in enumerate(batch['steps']):
                value=step['values'][j]
                chosen=step['destinations'][j]
                if i<4:
                    want=i
                    ideal=start[i] if i<2 else (i+turn)%4
                elif i<6:
                    want=i-4
                    ideal=lesson[want]
                else:
                    q=i-6
                    if q>=32:
                        bit=lesson[q-32]
                    elif q+1 in FAMILIES[0]:
                        bit=lesson[0]
                    elif q+1 in FAMILIES[1]:
                        bit=lesson[1]
                    else:
                        bit=BASE[q]
                    want=2+fit[seed]['rows'][q]['options'][bit]
                    ideal=value
                simulated[chosen]=value
                target[want]=ideal
                r=step['reads'][j]
                n=min(i+1,4)
                pred=np.asarray(r['score']).sum(axis=1).argmax(axis=1).tolist()[:n]
                low=[k for k,v in enumerate(r['coverage'][:n]) if sum(v)<=1.98]
                stats=step['stats'][j]
                bad=0 if stats is None else sum(v['rank']!=n or max(v['current'],v['spill'])>1e-6
                                               for v in stats.values())
                event=dict(routes=step['variants'][j],want=want,chosen=chosen,value=value,target=target[:n],sim=simulated[:n],
                    pred=pred,low=low,invalid=bad,reversedOK=pred==r['reverse'][:n] and
                    max(r['scoreGap'],r['coverGap'])<=1e-6,
                    mutated=step['before'][j]!=step['after'][j],
                    leakage=[] if previous is None else [k for k,x in enumerate(previous) if k!=chosen and x!=pred[k]])
                events.append(event)
                previous=pred
            out[seed+'/'+str(index)]=dict(events=events)
    return out


def metric(events):
    seq=events[6:]
    misses={k:[i for i,r in enumerate(seq,1) if r['routes'][k]!=r['want']] for k in METHODS}
    changes={k:[i for i,r in enumerate(seq,1) if r['routes'][k]!=r['chosen']] for k in METHODS}
    g=dict(miss=misses,changes=changes,
           storage=sum(sum(x!=y for x,y in zip(r['pred'],r['sim'])) for r in events),
           wrong=sum(sum(x!=y for x,y in zip(r['pred'][2:],r['target'][2:])) for r in seq),
           feedback=sum(r['pred'][:2]!=r['target'][:2] for r in events[5:]),
           collateral=sum(len(r['leakage']) for r in events),uncovered=sum(len(r['low']) for r in events),
           constraints=sum(r['invalid'] for r in events),reverse=sum(not r['reversedOK'] for r in events))
    return g


def score(rows,fit):
    groups={n:metric(r['events']) for n,r in rows.items()}
    checks={}
    targets=set.union(*FAMILIES)
    controls=set(range(1,33))-targets
    for seed in map(str,SEEDS):
        gs=[groups[seed+'/'+str(i)] for i in range(16)]
        checks[seed+'/storage']=not any(g[k] for g in gs for k in (
            'storage','feedback','collateral','uncovered','constraints','reverse'))
        checks[seed+'/table']=not any(g['changes']['table'] or g['changes'][MAIN] for g in gs)
        checks[seed+'/recall']=not any(set(g['miss'][MAIN])&{33,34} for g in gs)
        checks[seed+'/initial']=all(len({tuple(g['miss'][MAIN]) for g in gs[i::4]})==1 for i in range(4))
        checks[seed+'/transfer']=all(len(targets.intersection(g['miss'][MAIN]))<=1 for g in gs)
        checks[seed+'/retain']=not any((set(g['miss'][MAIN])-set(g['miss']['frozen']))&controls for g in gs)
        checks[seed+'/local']=all(set(g['changes'][k])==FAMILIES[i]|{33+i}
            for g in gs for i,k in enumerate(('flipA','flipB')))
        total=lambda k:sum(len(targets.intersection(g['miss'][k])) for g in gs)
        checks[seed+'/gain']=total(MAIN)<min(total('initial'),total('frozen'))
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
