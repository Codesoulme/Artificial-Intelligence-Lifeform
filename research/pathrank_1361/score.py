"""Measure coverage, artificial certainty and decision cost separately."""
from pathlib import Path
import sys
import time
from train import ROOT,read,save,digest,SEEDS,ARMS,MAIN


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for s in map(str,SEEDS):
        for key,r in read(root/(s+'.json.gz')).items():
            joint=r['joint']
            known=[v in (0,1000000) for v in joint]
            truth=r['truth']
            results={}
            for m,a in dict(r['results'],joint=dict(values=joint,steps=[],count=r['possible'],retained=True)).items():
                v=a['values']
                actions=[1 if x>=750000 else 0 if x<=250000 else -1 for x in v]
                wrong=[x>=0 and x!=y for x,y in zip(actions,truth)]
                stats=dict(correct=sum(x==y for x,y in zip(actions,truth)),wrong=sum(wrong),skip=actions.count(-1),
                           cost=4*sum(wrong)+actions.count(-1),known=sum(known),
                           knownError=sum(c and w for c,w in zip(known,wrong)),
                           missed=sum(c and x<0 for c,x in zip(known,actions)),
                           collapsed=sum(not c and x in (0,1000000) for c,x in zip(known,v)),
                           actual=sum((x-y*1000000)**2 for x,y in zip(v,truth)),
                           deviation=sum((x-y)**2 for x,y in zip(v,joint)),
                           found=int(a['count']>0),retained=int(a['retained']),
                           full=int(a['count']==r['possible']),coverage=round(1e6*a['count']/r['possible']),
                           checks=sum(z['checks'] for z in a['steps']))
                results[m]=dict(stats=stats,actions=actions)
            rows[s+'/'+key]=results
    return rows


def score(rows,fit):
    checks={}
    groups={}
    for s in map(str,SEEDS):
        checks[s+'/regression']=sum(rows[s+'/5/'+str(i)][MAIN]['stats']['correct'] for i in [96,97])==5
    for size in fit['sizes']:
        pairs=[]
        for s in map(str,SEEDS):
            k=s+'/'+str(size)
            r=[rows[k+'/'+str(i)] for i in range(96)]
            g={m:{f:sum(z[m]['stats'][f] for z in r) for f in r[0][m]['stats']} for m in r[0]}
            groups[k]=g
            pairs.append(g)
            x=g[MAIN]
            checks[k+'/found']=x['found']==96
            checks[k+'/known']=x['knownError']==x['missed']==0
            checks[k+'/collapsed']=20*x['collapsed']<=1536-x['known']
            for m in ARMS[1:]:
                checks[k+'/'+m]=x['retained']>=g[m]['retained']
        for m in ARMS[1:]:
            checks[str(size)+'/'+m]=sum(r[MAIN]['cost'] for r in pairs)<sum(r[m]['cost'] for r in pairs)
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
    print('Checked ranking',doc['keep'])
