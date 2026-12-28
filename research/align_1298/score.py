"""Separate correct actions, incorrect actions and abstentions."""
from pathlib import Path
import sys
import time
from train import ROOT,MAIN,SEEDS,METHODS,digest,teacher,load,read,save


def evaluate(fit,root=ROOT/'results'):
    target=load('fit.json')[1]
    rows={}
    for seed in map(str,SEEDS):
        results=read(root/(seed+'.json.gz'))
        for n,result in enumerate(results):
            order=fit['cases'][n]['order']
            for stage,block in enumerate(result['blocks']):
                tests=[]
                for j,r in enumerate(block):
                    for k,i in enumerate(order):
                        truth=teacher(1,target['objects'][i+5])[j]^int(stage==1 and i%4==2)
                        tests.append(dict(item=i,person=j,want=truth,actions={m:r['actions'][m][k] for m in METHODS}))
                rows[f'{seed}/{stage}/{n}']=tests
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for stage in range(2):
            key=f'{seed}/{stage}'
            tests=[x for n in range(24) for x in rows[key+'/'+str(n)]]
            counts={}
            for m in METHODS:
                z=dict(correct=0,wrong=0,skip=0,unknown=0)
                for x in tests:
                    y=x['actions'][m]
                    z['skip' if y is None else 'correct' if y==x['want'] else 'wrong']+=1
                    z['unknown']+=int(y is not None and x['actions']['ideal'] is None)
                counts[m]=z
            checks[key+'/same']=all(x['actions'][MAIN]==x['actions']['ideal'] for x in tests)
            checks[key+'/safe']=all(counts[m]['wrong']==counts[m]['unknown']==0 for m in METHODS if m not in ('naive','bad','swap'))
            checks[key+'/gain']=counts[MAIN]['correct']>counts['none']['correct'] and 4*counts[MAIN]['correct']>sum(
                counts['one'+str(i)]['correct'] for i in range(4))
            checks[key+'/swap']=counts['swap']['wrong']>0
            groups[key]=counts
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
    print('Checked frozen interventions',doc['checks'],doc['keep'])
