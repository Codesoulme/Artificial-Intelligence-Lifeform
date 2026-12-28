"""Score decisions and unresolved cases independently of fast-state correctness."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,SEEDS,read,save,digest,views,teacher,ask,decide

METHODS=(MAIN,'table','given','ideal4','all8')


def compare(fit,c,j,hist,i,live):
    case=fit['cases'][c]
    matrix=[teacher(c//2,x) for x in [case['support']]+case['pool']+case['test']]
    raw=views(fit,c,'raw')
    given=views(fit,c,'given')
    oracle=[r[:4] for r in matrix]
    answers=[]
    for _ in range(2):
        q=ask(given,answers)
        if q is None:
            break
        answers.append((q,matrix[q+1][j]))
    pred=dict(live=live,table=decide(raw,hist,i),given=decide(given,answers,i),
              ideal4=decide(oracle,hist,i),all8=decide(matrix,hist,i))
    return dict(want=matrix[i+5][j],pred=pred,given=[q for q,_ in answers],
                givenKnown=decide(matrix,answers,i) is not None)


def evaluate(fit,root=ROOT/'results'):
    out={}
    for turn,seed in enumerate(map(str,SEEDS)):
        doc=read(root/(seed+'.json.gz'))
        for c,batch in enumerate(doc['groups']):
            for j in range(8):
                events=[]
                sim=[None]*4
                hist=[]
                prev=[]
                for i,s in enumerate(batch['steps']):
                    k=s['destinations'][j]
                    value=s['values'][j]
                    query=s['queries'][j]
                    if k is not None:
                        sim[k]=value
                    if query is not None:
                        hist.append((query,value))
                    cmp=None
                    if i>=6:
                        cmp=compare(fit,c,j,hist,i-6,
                                    None if k is None else (k-2)^turn)
                    n=min(i+1,4)
                    r=s['reads'][j]
                    pred=np.asarray(r['score']).sum(axis=1).argmax(axis=1).tolist()[:n]
                    stats=s['stats'][j]
                    bad=0 if stats is None else sum(x['rank']!=n or max(x['current'],x['spill'])>1e-6
                                                    for x in stats.values())
                    events.append(dict(q=query,value=value,k=k,sim=sim[:n],read=pred,compare=cmp,
                        low=sum(sum(c)<=1.98 for c in r['coverage'][:n]),invalid=bad,
                        reverse=pred!=r['reverse'][:n] or max(r['scoreGap'],r['coverGap'])>1e-6,
                        spill=sum(v!=pred[m] for m,v in enumerate(prev) if m!=k),
                        changed=s['before'][j]!=s['after'][j]))
                    prev=pred
                out[seed+'/'+str(c)+'/'+str(j)]=events
    return out


def metric(events):
    tests=[e['compare'] for e in events[6:]]
    qs=[e['q'] for e in events if e['q'] is not None]
    result={}
    for name in METHODS:
        z=dict.fromkeys(['correct','spread','miss','defer','unsafe','unneeded'],0)
        for r in tests:
            p=r['pred'][name]
            known=r['givenKnown'] if name=='given' else r['pred']['all8'] is not None
            z['unsafe']+=int(p is not None and not known)
            z['unneeded']+=int(p is None and known)
            z['defer' if p is None else 'correct' if p==r['want'] else 'spread' if p else 'miss']+=1
        result[name]=z
    return dict(methods=result,qs=qs,given=tests[0]['given'],
                sameError=sum(r['pred'][MAIN] is not None and r['pred'][MAIN]!=r['want']
                              and r['pred'][MAIN]==r['pred']['ideal4'] for r in tests),
                storage=sum(e['spill']+e['low']+e['invalid']+e['reverse']+int(e['read']!=e['sim'])+
                         int(e['k'] is None and e['changed']) for e in events),
                table=sum(c['pred'][MAIN]!=c['pred']['table'] for c in tests))


def score(rows,fit):
    groups={k:metric(v) for k,v in rows.items()}
    checks={}
    for seed in map(str,SEEDS):
        for c in range(4):
            key=seed+'/'+str(c)+'/'
            gs=[groups[key+str(j)] for j in range(8)]
            checks[key+'storage']=all(not (g['storage'] or g['table']) for g in gs)
            a=[g['methods'][MAIN] for g in gs]
            checks[key+'familiar']=all(not (z['spread']+z['miss']) for z in a[:4]) and sum(
                z['correct'] for z in a[:4])>=(30 if c%2 else 48)
            checks[key+'new']=all(not (z['spread']+z['miss']+z['unsafe']+z['unneeded']) for z in a[4:])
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
