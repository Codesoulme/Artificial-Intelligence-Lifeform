"""Separate routing with stored answers, a table, and policy-only trials."""
from pathlib import Path
import sys
import time
import numpy as np
from train import (ROOT,SEEDS,MAIN,read,save,digest,predictions,select,teacher,
                   compatible,decide)


def population(cfg):
    pool,test=cfg['pool'],cfg['test']
    matrix=predictions(pool)
    query=predictions(test)
    direct=np.array([[(n>>i)&1 for n in range(64)] for i in range(6)])
    rows=[]
    for p in range(64):
        ids=[]
        answers=[]
        for _ in range(6):
            q=select(matrix,ids,answers)
            ids.append(q)
            answers.append(teacher(p,pool[q]))
        truth=np.array([teacher(p,w) for w in test])
        def count(rem):
            a=query[:,rem]
            if not len(rem):
                return [0,0]
            unique=a.min(1)==a.max(1)
            return [int((unique&(a[:,0]==truth)).sum()),int((unique&(a[:,0]!=truth)).sum())]
        def control(ix):
            return count(compatible(matrix,ix,[teacher(p,pool[q]) for q in ix]))
        rows.append(dict(ids=ids,active=control(ids),fixed=control(list(range(6))),
            single=count(compatible(direct,list(range(6)),direct[:,p])),
            random=[control(ix) for ix in cfg['random']]))
    return rows


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for turn,seed in enumerate(map(str,SEEDS)):
        cfg=fit[seed]
        data=read(root/(seed+'.json.gz'))
        matrix=predictions(cfg['pool'])
        tests=predictions(cfg['test'])
        pupils=[]
        for j,p in enumerate(cfg['people']):
            events=[]
            sim=[None]*8
            goal=[0,1]
            ids=[]
            prev=[]
            for i,s in enumerate(data['steps']):
                k=s['destinations'][j]
                value=s['values'][j]
                cmp=None
                if i<6:
                    ids.append(s['questions'][j])
                if i>=8:
                    test=tests[i-8]
                    want=6+(teacher(p,cfg['test'][i-8])^turn)
                    goal[want-6]=value
                    choice=dict(live=k,table=decide(matrix,ids,sim[:6],test,turn),
                                frozen=decide(matrix,[],[],test,turn),
                                shift=decide(matrix,ids,prev[1:6]+prev[:1],test,turn))
                    cmp=dict(choices=choice,want=want,goal=goal.copy())
                if k is not None:
                    sim[k]=value
                n=min(i+1,8)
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
            pupils.append(dict(person=p,ids=ids,events=events))
        rows[seed]=dict(pop=population(cfg),pupils=pupils)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for key,row in rows.items():
        pop=row['pop']
        sums={m:np.sum([v[m] for v in pop],axis=0).tolist() for m in ('active','fixed','single')}
        sums['random']=np.sum([v['random'] for v in pop],axis=(0,1)).tolist()
        metrics={m:[0,0,0] for m in ('live','table','frozen','shift')}
        faults=diff=damage=pairs=both=0
        for pupil in row['pupils']:
            events=pupil['events']
            faults+=int(pupil['ids']!=pop[pupil['person']]['ids'])
            for e in events:
                faults+=e['low']+e['invalid']+e['spill']+int(e['reverse'])+int(e['sim']!=e['read'])
                faults+=int(e['k'] is None and e['changed'])
            for e in events[8:]:
                c=e['compare']
                for m,v in c['choices'].items():
                    metrics[m][2 if v is None else int(v!=c['want'])]+=1
                diff+=int(c['choices']['live']!=c['choices']['table'])
                damage+=sum(x!=y for x,y in zip(e['read'][6:],c['goal']))
            for x,y in zip(events[8::2],events[9::2]):
                if x['compare']['want']!=y['compare']['want']:
                    pairs+=1
                    both+=int(all(e['k']==e['compare']['want'] for e in (x,y)))
        groups[key]=dict(sums=sums,metrics=metrics,faults=faults,diff=diff,damage=damage,pairs=pairs,both=both)
        a,b=sums['active']
        checks[key+'/pop']=a>=922 and b==0 and a>sums['fixed'][0] and a*32>sums['random'][0]
        checks[key+'/single']=sums['single']==[1024,0]
        v,w,_=metrics['live']
        checks[key+'/live']=v>=116 and w==0 and v>max(metrics[m][0] for m in ('frozen','shift'))
        checks[key+'/storage']=faults==diff==0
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
    print('Checked ordered actions',doc['keep'])
