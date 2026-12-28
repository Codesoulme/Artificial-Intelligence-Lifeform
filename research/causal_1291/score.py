"""Evaluate intended edits, realized edits and storage drift separately."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,ARMS,SEEDS,read,save,digest
from causal_1291.stream import Controller
from itertools import combinations
from inquiry_1290.train import select
import random

POOL=[1,0,0,1,0,0,1,1,1,0,0,1]
UNSEEN=[0,1,1,0,0,1,1,0,1,0,0,1]
OLD=[0,1,0,1,1,0,0,0,1,0,1,1,0,1,0,1,1,0,0,1]


def targets(case):
    return [POOL[k] for k in case['order']]+UNSEEN+OLD


def experiment(case,t,arm,schedule):
    agent=Controller(arm,t,schedule)
    bits=[]
    used=[]
    errors=[]
    for q,(r,label) in enumerate(zip(case['rows'],targets(case))):
        if agent.ask(q,r,bits):
            used.append(q)
            agent.memory.append(r)
            bits.append(label)
        if (agent.evaluate(r,bits)>0)!=label:
            errors.append(q+1)
    return dict(asked=used,miss=errors)


def sweeps(case,t):
    random_pairs=[experiment(case,t,'random',p) for p in combinations(range(14),2)]
    orders=[]
    rng=random.Random(129103)
    cal=read(ROOT.parent/'inquiry_1290/results/fit.json')['calibration']
    for rep in range(32):
        perm=rng.sample(range(14),14)
        shuffled=dict(rows=[case['rows'][i] for i in perm]+case['rows'][14:],
                      order=[case['order'][i] for i in perm])
        one={'perm':perm}
        plans={'online':[],'early':[],'random':rng.sample(range(14),2),
               'batch':select(shuffled['rows'][:14],cal,0)['risk']}
        for a,plan in plans.items():
            one[a]=experiment(shuffled,t,a,plan)
        orders.append(one)
    return dict(pairs=random_pairs,orders=orders)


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
            observed=[]
            for i,step in enumerate(doc['steps']):
                value=step['values'][j]
                turn=int(seed==283000)
                chosen=step['destinations'][j]
                ask=4<=i<32 and i%2==0
                if i<4:
                    want=i
                    ideal=0 if i<2 else (i+turn)%4
                else:
                    q=(i-4)//2 if i<32 else i-18
                    case=fit[str(seed)]
                    bit=targets(case)[q]
                    if ask:
                        want=None
                        if chosen is not None:
                            want=len(observed)
                            observed.append(q)
                        ideal=bit
                    else:
                        want=2+case['rows'][q]['options'][bit]
                        ideal=value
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
                event=dict(ask=ask,want=want,chosen=chosen,value=value,target=target[:n],sim=simulated[:n],
                    pred=pred,low=low,invalid=bad,reversedOK=pred==r['reverse'][:n] and
                    max(r['scoreGap'],r['coverGap'])<=1e-6,
                    mutated=step['before'][j]!=step['after'][j],
                    leakage=[] if previous is None else [k for k,x in enumerate(previous) if k!=chosen and x!=pred[k]])
                events.append(event)
                previous=pred
            out[str(seed)+'/'+arm]=dict(events=events,asked=observed,
                restored=events[-1]['pred']==events[3]['pred'],
                identical=doc['steps'][-1]['after'][j]==doc['steps'][3]['after'][j])
    return out


def score(rows,fit):
    groups={}
    checks={}
    for name,result in rows.items():
        events=result['events']
        seq=[r for r in events[4:] if not r['ask']]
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
        g['live']=sum(i<=14 for i in g['miss'])
        g['transfer']=sum(14<i<=26 for i in g['miss'])
        g['old']=sum(i>26 for i in g['miss'])
        g['asked']=result['asked']
        g['afterBudget']=sum(g['asked'][-1]+1<i<=14 for i in g['miss']) if g['asked'] else None
        groups[name]=g
        checks[name]=not any(g[k] for k in ('storage','ghost','collateral','uncovered','constraints','reverse'))
        if name.endswith('/oracle'):
            checks[name]&=not (g['wrong'] or g['miss'])
        checks[name]&=len(g['asked'])==(0 if name.split('/')[1] in ('oracle','frozen') else 2)
    sims={}
    for seed in map(str,SEEDS):
        sims[seed]=tests=sweeps(fit[seed],fit['threshold'])
        at=lambda a:groups[seed+'/'+a]
        main=at(MAIN)
        frozen=at('frozen')
        checks[seed+'/stream']=main['live']<frozen['live'] and main['wrong']<frozen['wrong']
        checks[seed+'/transfer']=main['transfer']<frozen['transfer'] and 91*main['transfer']<sum(
            sum(14<i<=26 for i in e['miss']) for e in tests['pairs'])
        checks[seed+'/retain']=not ({i for i in main['miss'] if i>26}-set(frozen['miss']))
        checks[seed+'/read']=len(main['miss'])<min(len(at(a)['miss']) for a in ('exact','inverted'))
        total=lambda a:sum(len(r[a]['miss']) for r in tests['orders'])
        checks[seed+'/orders']=total(MAIN)<total('random') and total(MAIN)<=total('early')
        checks[seed+'/budget']=len({fit[seed]['order'][i] for i in main['asked']})==2
    return dict(groups=groups,checks=checks,sims=sims,keep=all(checks.values()))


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
