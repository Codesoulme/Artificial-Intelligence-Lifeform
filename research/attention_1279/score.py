"""Score locked models on regression and fresh controlled combinations."""
from train import ROOT,read,digest,save,MAIN,METHODS,TASKS,features,design,teaching,phrases,quartet
from pathlib import Path
import sys
import time
import numpy as np


def scenarios():
    old=[{k:r[k] for k in ('text',*TASKS)} for r in read(ROOT.parent/'mandarin_1278/transfer.json.gz')]
    seen={s[1:].removeprefix('提供') if s[1:].startswith('提供') else s[2:]
          for r in teaching()[0]['extended']+old for s in r['text'][:-1].split('，')}
    bank=[[s for s in group if s not in seen] for group in phrases(2)]
    new=[]
    for a,b in [(0,1),(0,2),(1,2)]:
        for x in bank[a]:
            for y in bank[b]:
                new.extend(quartet(a,b,x,y,'提供'))
    assert new and len(set(r['text'] for r in new))==len(new)
    return dict(old=old,fresh=new)


def evaluate(fit):
    data=scenarios()
    predictions={}
    for name,f in fit.items():
        for part,rows in data.items():
            x,m=features([r['text'] for r in rows],f['alphabet'])
            group={}
            for method,h in f['models'].items():
                z,_=design(x,m,np.asarray(h['g']),method)
                group[method]=(z@np.array(h['w'])).argmax(1).tolist()
            predictions[name+'/'+part]=group
    return dict(data=data,predictions=predictions)


def score(rows,fit):
    groups={}
    for name,group in rows['predictions'].items():
        level,task,part=name.split('/')
        gold=[r[task] for r in rows['data'][part]]
        groups[name]={}
        for method,v in group.items():
            wrong=[i for i,y in enumerate(gold) if v[i]!=y]
            groups[name][method]=dict(n=len(gold),errors=len(wrong),wrong=wrong,
                forced=sum(gold[i]==2 for i in wrong),refused=sum(v[i]==2 for i in wrong),
                quartets=len(gold)//4-len({i//4 for i in wrong}),
                flips=sum(v[i]!=v[i+1] for i in range(0,len(v),2)))
    checks={}
    for level in MAIN:
        subsets=[groups[level+'/'+task+'/'+part] for task in TASKS for part in ('old','fresh')]
        checks[level]=all(g['gate']['errors']==0 for g in subsets) and all(
            g[k]['errors']>0 for g in subsets[1::2] for k in ('order','mean'))
    return dict(groups=groups,checks=checks,keep=checks['extended'])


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
    print('Checked held-out combinations',doc['checks'],doc['keep'])
