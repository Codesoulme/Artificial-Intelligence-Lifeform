"""Separate lesson retention from the downstream external decision."""
from pathlib import Path
from collections import Counter
import sys
import time
import numpy as np
from train import ROOT,SEEDS,read,save,digest,predictions,compatible


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for s in map(str,SEEDS):
        cfg=fit[s]
        data=read(root/(s+'.json.gz'))
        matrix=predictions(cfg['bank'])
        tests=predictions(cfg['tests'])
        pupils=[]
        for j,lesson in enumerate(cfg['lessons']):
            def answers(values):
                seen=[(k,x) for k,x in zip(lesson['ids'],values) if x!=2]
                keep=compatible(matrix,[q for q,v in seen],[v for q,v in seen])
                return [int(r[0]) if len(keep) and np.all(r==r[0]) else None for r in tests[:,keep]]
            events=[]
            table=[]
            prev=[]
            for i,step in enumerate(data['steps']):
                k=step['destinations'][j]
                v=step['values'][j]
                if i<6:
                    table.append(v)
                else:
                    table[k]=v
                n=len(table)
                r=step['reads'][j]
                live=np.asarray(r['score'])[:n].sum(1).argmax(1).tolist()
                stats=step['stats'][j]
                low=sum(float(np.mean(c))<=.99 for c in r['coverage'][:n])
                invalid=sum(x['rank']!=n or x['current']>1e-6 or x['spill']>1e-6 for x in stats.values())
                reverse=live!=r['reverse'][:n] or max(r['scoreGap'],r['coverGap'])>1e-6
                spill=sum(x!=live[a] and a!=k for a,x in enumerate(prev))
                panel={}
                if i>=5:
                    if i==5:
                        frozen=live
                    panel=dict(live=answers(live),table=answers(table),frozen=answers(frozen),
                               delay=answers(prev if i>5 else live))
                events.append(dict(live=live,table=table.copy(),low=low,invalid=invalid,reverse=reverse,
                                   spill=spill,panel=panel,stamp=step['after'][j]))
                prev=live
            pupils.append(events)
        rows[s]=pupils
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for s,pupils in rows.items():
        g=Counter()
        for events in pupils:
            for e in events:
                g['slots']+=len(e['table'])
                g['errors']+=sum(x!=y for x,y in zip(e['live'],e['table']))
                for m in ('low','invalid','reverse','spill'):
                    g[m]+=int(e[m])
                p=e['panel']
                for m in p:
                    g[m]+=sum(x==y for x,y in zip(p[m],p['table']))
            panels=[e['panel'] for e in events[5:]]
            a,b,c,d,e=[p['table'] for p in panels]
            g['flips']+=sum(x is not None and y is not None and x!=y for x,y in zip(a,b))
            g['withdraw']+=sum(x is not None and y is None for x,y in zip(b,c))
            g['relearn']+=sum(x is None and y is not None for x,y in zip(c,d))
            g['unsupported']+=sum(x is not None and y is None for x,y in zip(panels[2]['live'],c))
            g['sameStamp']+=int(events[5]['stamp']==events[9]['stamp'])
            g['restored']+=int(panels[0]['live']==panels[4]['live'] and panels[1]['live']==panels[3]['live'])
        groups[s]=dict(g)
        checks[s+'/state']=not any(g[k] for k in ['low','invalid','reverse','spill','errors'])
        checks[s+'/match']=g['live']==g['table']==640 and not g['unsupported'] and g['restored']==8
        checks[s+'/change']=min(g[k] for k in ['flips','withdraw','relearn'])>=16
        checks[s+'/controls']=g['live']>max(g['delay'],g['frozen'])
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
    print('Checked intervention outcomes',doc['keep'])
