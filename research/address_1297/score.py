"""Independently compare direct reads with a table and interventions."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,SEEDS,MAIN,read,save,digest,teacher,address

METHODS=('live','table','clear','shift','stale')


def route(v,turn):
    return None if v not in (0,1) else 16+(turn^v)


def evaluate(fit,root=ROOT/'results'):
    out={}
    for turn,seed in enumerate(map(str,SEEDS)):
        doc=read(root/(seed+'.json.gz'))
        for d,batch in enumerate(doc['groups']):
            for j in range(8):
                events=[]
                sim=[None]*18
                prev=[]
                for i,s in enumerate(batch['steps']):
                    k=s['destinations'][j]
                    value=s['values'][j]
                    cmp=None
                    if 21<=i<33 or i>=35:
                        source=1-d if i<33 else d
                        ix=i-16 if i<33 else i-30
                        p=address(fit[source]['bits'][ix])
                        want=teacher(source,fit[source]['objects'][ix])[j]
                        if i>=35 and p==address(fit[source]['bits'][fit[source]['teach'][1]]):
                            want=1-want
                        choices=dict(live=k,table=route(sim[p],turn),clear=None,shift=route(prev[p^1],turn),
                                     stale=route(events[20]['read'][p],turn))
                        cmp=dict(address=p,want=route(want,turn),choices=choices)
                    if k is not None:
                        sim[k]=value
                    n=min(i+1,18)
                    r=s['reads'][j]
                    pred=np.asarray(r['score']).sum(axis=1).argmax(axis=1).tolist()[:n]
                    stats=s['stats'][j]
                    bad=0 if stats is None else sum(x['rank']!=n or max(x['current'],x['spill'])>1e-6
                                                    for x in stats.values())
                    events.append(dict(value=value,k=k,sim=sim[:n],read=pred,compare=cmp,
                        low=sum(sum(c)<=1.98 for c in r['coverage'][:n]),invalid=bad,
                        reverse=pred!=r['reverse'][:n] or max(r['scoreGap'],r['coverGap'])>1e-6,
                        spill=sum(v!=pred[m] for m,v in enumerate(prev) if m!=k),
                        changed=s['before'][j]!=s['after'][j]))
                    prev=pred
                out[seed+'/'+str(d)+'/'+str(j)]=events
    return out


def metric(events):
    blocks=[]
    changes=[]
    for block in (events[21:33],events[35:]):
        result={}
        for name in METHODS:
            z=dict(correct=0,wrong=0,skip=0)
            for e in block:
                c=e['compare']
                p=c['choices'][name]
                z['skip' if p is None else 'correct' if p==c['want'] else 'wrong']+=1
            result[name]=z
        blocks.append(result)
    for q,(a,b) in enumerate(zip(events[21:33],events[35:]),1):
        if a['k']!=b['k']:
            changes.append(q)
    return dict(blocks=blocks,changes=changes,
                storage=sum(e['spill']+e['low']+e['invalid']+e['reverse']+int(e['read']!=e['sim'])+
                         int(e['k'] is None and e['changed']) for e in events),
                table=sum(e['k']!=e['compare']['choices']['table'] for e in events if e['compare']))


def score(rows,fit):
    groups={k:metric(v) for k,v in rows.items()}
    checks={}
    for seed in map(str,SEEDS):
        for d in range(2):
            key=seed+'/'+str(d)+'/'
            gs=[groups[key+str(j)] for j in range(8)]
            checks[key+'storage']=all(not (g['storage'] or g['table']) for g in gs)
            checks[key+'forward']=all(g['blocks'][0][MAIN]==dict(correct=9,wrong=0,skip=3) for g in gs)
            checks[key+'return']=all(g['blocks'][1][MAIN]['correct']==12 and g['changes']==[1,3,5,7,9,11] for g in gs)
            def total(m,i):
                return sum(g['blocks'][i][m]['correct'] for g in gs)
            checks[key+'gain']=all(total(MAIN,i)>max(total('clear',i),total('shift',i)) for i in (0,1)) and (
                total(MAIN,1)>total('stale',1))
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
