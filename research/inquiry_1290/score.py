"""Evaluate intended edits, realized edits and storage drift separately."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,ARMS,SEEDS,read,save,digest
from adapt import policy
from itertools import combinations
GOLD=[0,1,0,1,1,1,1,1,0,1,0,1,1,0,1,0,1,0,1,0,1,0,0,1,1,0,0,1,0,1,0,0,0,1,1,1,1,0,0,1,0,1,0,1]


def enumerate_pairs(case,turn):
    data=case['rows']
    result=[]
    for pair in combinations(range(12),2):
        answers=[(i,GOLD[i]^turn) for i in pair]
        bits=policy('random',data,answers,0.)
        wrong=[i for i,(r,z) in enumerate(zip(data,bits)) if r['options'][z]!=(GOLD[i]^turn)]
        result.append(dict(pair=list(pair),miss=wrong))
    return result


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
                if i<4:
                    want=i if i<4 else i%2
                    ideal=want^turn if want<2 else (want+turn)%4
                else:
                    q=i-4
                    want=2+(GOLD[q]^turn)
                    ideal=value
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
                event=dict(want=want,chosen=chosen,value=value,target=target[:n],sim=simulated[:n],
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
        g['miss']=[i for i,r in enumerate(seq,1) if r['chosen']!=r['want']]
        g['pool']=sum(i<=12 for i in g['miss'])
        g['novel']=sum(12<i<=24 for i in g['miss'])
        g['old']=sum(i>24 for i in g['miss'])
        g['cost']=g['lost']+4*g['misroute']
        groups[name]=g
        checks[name]=not any(g[k] for k in ('storage','ghost','collateral','uncovered','constraints','reverse'))
        if name.split('/')[1]=='oracle':
            checks[name]&=not any(g[k] for k in ('wrong','lost','stray','misroute'))
    pairs={}
    for turn,seed in enumerate(map(str,SEEDS)):
        at=lambda a:groups[seed+'/'+a]
        frozen=at('frozen')
        main=at(MAIN)
        pairs[seed]=enumerate_pairs(fit[seed],turn)
        for a in ('risk','random','margin','conflict'):
            query=sorted(fit[seed]['picks'][a])
            item,=[r for r in pairs[seed] if r['pair']==query]
            checks[seed+'/pair-'+a]=at(a)['miss']==[i+1 for i in item['miss']]
        checks[seed+'/retain']=not ({i for i in main['miss'] if i>24}-set(frozen['miss']))
        checks[seed+'/novel']=main['novel']<frozen['novel'] and 66*main['novel']<sum(
            sum(12<=i<24 for i in r['miss']) for r in pairs[seed])
        checks[seed+'/damage']=main['wrong']<frozen['wrong'] and main['cost']<frozen['cost']
        checks[seed+'/selection']=all(len(main['miss'])<=len(at(a)['miss']) for a in ('margin','conflict')) and (
            66*len(main['miss'])<sum(len(r['miss']) for r in pairs[seed]))
    return dict(groups=groups,checks=checks,pairs=pairs,keep=all(checks.values()))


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
