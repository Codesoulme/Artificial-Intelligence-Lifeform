"""Score decisions and unresolved cases independently of fast-state correctness."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,SEEDS,read,save,digest,PAIRS,decide,votes,remaining

METHODS=(MAIN,'table','passive','broad','narrow')+tuple('random'+str(i) for i in range(6))
KEYS=('correct','spread','miss','defer','unneeded','unsafe','deferredYes')


def compare(d,case,w,hist,bits,row,live):
    pool=[votes(d,r)[w] for r in case['pool']]
    full=list(enumerate(pool))
    target=votes(d,row)[w]
    pred=dict(live=live,table=decide(d,case,hist,row),passive=decide(d,case,[],row),
              broad=1,narrow=votes(d,row)[0])
    for n,pair in enumerate(PAIRS):
        pred['random'+str(n)]=decide(d,case,[(i,pool[i]) for i in pair],row)
    flips=[]
    for i in range(len(hist)):
        alt=[(q,bits[k]^int(i==k)) for k,(q,_) in enumerate(hist)]
        flips.append(dict(pred=decide(d,case,alt,row),valid=bool(remaining(d,case,alt))))
    return dict(want=target,known=decide(d,case,full,row) is not None,pred=pred,flips=flips)


def evaluate(fit,root=ROOT/'results'):
    out={}
    for turn,seed in enumerate(map(str,SEEDS)):
        doc=read(root/(seed+'.json.gz'))
        for d,batch in enumerate(doc['groups']):
            for j in range(8):
                case=fit[d*2+j//4]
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
                        cmp=compare(d,case,j%4,hist,prev[:len(hist)],case['test'][i-6],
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
                out[seed+'/'+str(d)+'/'+str(j)]=events
    return out


def metric(events):
    tests=[e['compare'] for e in events[6:]]
    qs=[e['q'] for e in events if e['q'] is not None]
    result={}
    for name in METHODS:
        result[name]=dict.fromkeys(KEYS,0)
        for c in tests:
            p=c['pred'][name]
            t=c['want']
            if p is None:
                result[name]['unneeded' if c['known'] else 'defer']+=1
                result[name]['deferredYes']+=t
            else:
                result[name]['unsafe']+=int(not c['known'])
                result[name]['correct' if p==t else 'spread' if p else 'miss']+=1
    return dict(methods=result,qs=qs,changed=[sum(c['flips'][i]['valid'] and
                c['flips'][i]['pred']!=c['pred'][MAIN] for c in tests) for i in range(len(qs))],
                storage=sum(e['spill']+e['low']+e['invalid']+e['reverse']+int(e['read']!=e['sim'])+
                         int(e['k'] is None and e['changed']) for e in events),
                table=sum(c['pred'][MAIN]!=c['pred']['table'] for c in tests))


def score(rows,fit):
    groups={k:metric(v) for k,v in rows.items()}
    checks={}
    for seed in map(str,SEEDS):
        for d in range(2):
            key=seed+'/'+str(d)+'/'
            gs=[groups[key+str(j)] for j in range(8)]
            checks[key+'storage']=all(not (g['storage'] or g['table']) for g in gs)
            checks[key+'queries']=all(len(g['qs'])==2-j//4 and min(g['changed'],default=0)>0 for j,g in enumerate(gs))
            checks[key+'actions']=all(not any(g['methods'][MAIN][k] for k in ('miss','spread','unsafe','unneeded'))
                                      for g in gs)
            total=lambda m:sum(g['methods'][m]['correct'] for g in gs[:4])
            checks[key+'gain']=total(MAIN)==48 and all(total(m)<48 for m in ('passive','broad','narrow')) and sum(
                total(m) for m in METHODS[5:])<6*48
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
