"""Paired readout experiments on one history under two demonstrated conventions."""
from collections import Counter,defaultdict
from pathlib import Path
import time
import sys
from train import ROOT,MAIN,TASKS,parameters,archive,save,read,digest,encode,answer,MEMBERS

CONTROLS=('closed','long','switched','silent')


def predict(bag,fit,params):
    def choose(rules,close=False):
        choices={tuple((i,v) for i,c,v in bag if c in MEMBERS[r] and (not close or c in fit['support']))
                 for r in rules}
        if len(choices)!=1:
            return None,[],True
        subset=choices.pop()
        return answer([v for i,v in subset],params),[i for i,v in subset],False
    y,indices,tie=choose(fit['short'])
    return dict(main=y,indices=indices,tie=tie,closed=choose(fit['short'],True)[0],
                long=choose(fit['long'])[0],silent=None)


def truth(q,items,bank,other):
    cue=69-q[2] if other else q[2]
    axis=int(cue==34)
    return [i for i,x in enumerate(items) if i in bank and x[2]==cue and x[axis]==q[axis]]


def missing(ids,bank):
    values={bank[i] for i in ids}
    return 6-sum(values) if len(ids)==len(values)==3 else None


def evaluate(model):
    rows={}
    params={n:parameters(n) for n in MAIN}
    for seed in (282000,283000):
        for layout in (34,35):
            doc=archive('offset_1272',f'{seed}-c{layout}.json.gz')
            qlist=doc['questions'][:6]
            items=doc['questions'][6:24]
            for j,episode in enumerate(doc['rows']):
                bank={}
                for step,e in enumerate(episode['steps'],1):
                    bank[e['item']]=e['receipt']
                    obs=e['read']
                    pool=[(i,items[i],obs['score'][i+6]) for i in sorted(bank) if sum(obs['coverage'][6+i])>1.98]
                    for side,q in enumerate(qlist):
                        key=f'{seed}-{layout}-{j}-{step:02}-{side}'
                        row=rows[key]={t:{} for t in TASKS}
                        for n in MAIN:
                            bag=encode(q,pool,params[n][0])
                            for task in TASKS:
                                fit=model[n][task][str(q[2])]
                                row[task][n]=predict(bag,fit,params[n])
                                novel=[i for i,c,v in bag if c not in fit['support']]
                                assert row[task].setdefault('novel',novel)==novel
                        for task,other in zip(TASKS,TASKS[::-1],strict=True):
                            a=row[task]
                            for n in MAIN:
                                a[n]['switched']=row[other][n]['main']
                            target=truth(q,items,bank,task=='cross')
                            gold=missing(target,bank)
                            kept=[i for i in target if i not in a['novel']]
                            a.update(target=target,gold=gold,essential=missing(kept,bank)!=gold,
                                     kind='incomplete' if len(target)<3 else 'conflict' if gold is None else 'complete')
    assert len(rows)==6912
    return rows


def score(rows,model):
    groups=defaultdict(Counter)
    different=Counter()
    for k,r in sorted(rows.items()):
        seed,layout,*_=k.split('-')
        if r['native']['gold']!=r['cross']['gold']:
            different.update(['all',layout,seed])
        for task,a in r.items():
            relevant=set(a['target'])
            new=set(a['novel'])
            tags=['all',layout,seed+'-'+layout,a['kind']]
            if new-relevant:
                tags.append('distractor')
            if new&relevant:
                tags.append('useful')
            if a['essential']:
                tags.append('essential')
            for n in MAIN:
                p=a[n]
                v=Counter(n=1,tie=int(p['tie']),extra=len(set(p['indices'])-relevant),
                          missed=len(relevant-set(p['indices'])))
                for mode in ('main',)+CONTROLS:
                    v[mode]=int(p[mode]!=a['gold'])
                for tag in tags:
                    groups['/'.join([n,task,tag])].update(v)
    checks={}
    for n in MAIN:
        checks[n+'-fit']=all(a['best']==0 and a['n']==576 for task in TASKS for a in model[n][task].values())
        for seed in ('282000','283000'):
            for task in TASKS:
                for layout in ('34','35'):
                    name=n+'/'+task+'/'+seed+'-'+layout
                    v=groups[name]
                    checks[name]=v['n']==1728 and sum(v[x] for x in ('main','tie','extra','missed'))==0 and (
                        task!='cross' or layout!='35' or all(v[x]>0 for x in CONTROLS))
        checks[n+'-novel']=groups[n+'/native/distractor']['n']>0 and groups[n+'/cross/essential']['n']>0
    return dict(groups={k:dict(c) for k,c in groups.items()},different=dict(different),
                checks=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model)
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
    print('Paired decisions',doc['different'],doc['keep'])
