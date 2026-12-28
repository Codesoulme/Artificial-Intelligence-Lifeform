"""Evaluate frozen states on retained, relocated, mixed and synonym clauses."""
from train import ROOT,MAIN,METHODS,TASKS,read,digest,save,parent,rewrite,encode,forward,stream
from pathlib import Path
import sys
import time
import numpy as np

STYLES=('A','B','ATail','BTail','mixA','mixB','synA','synB')


def tests():
    prior=parent('decisions.json.gz')['data']
    data={'old':prior['old']+prior['fresh']}
    for mode in STYLES:
        data[mode]=[rewrite(r,mode) for r in prior['fresh']]
    return data


def predict(d,z,w):
    logits,a=forward(d,z,w)
    return dict(pred=''.join(map(str,logits.argmax(1).tolist())),
                side=''.join('L' if p>0.5 else 'R' if p<0.5 else '=' for p in a))


def evaluate(fit):
    data=tests()
    trainsets,_=stream()
    out={}
    old=parent('fit.json')
    for task in TASKS:
        source=old['extended/'+task]
        cache={}
        for path,stages in fit.items():
            if not path.startswith(task+'/'):
                continue
            _,order,method=path.split('/')
            previous=None
            for i,h in enumerate(stages):
                name=path+'/'+str(i)
                key=(tuple(h['vocab']),method=='single')
                if key not in cache:
                    cache[key]={k:encode([r['text'] for r in rows],h['vocab'],source,method!='single')
                                for k,rows in data.items()}
                w=np.array(h['w'])
                drift=0.
                if i:
                    history=trainsets['old']+sum([trainsets[c] for c in order[:i-1]],[])
                    mat,_=encode([r['text'] for r in history],h['vocab'],source,method!='single')
                    change=w-np.pad(previous,(0,len(w)-len(previous)))
                    drift=float(abs(mat@change).max())
                out[name]=dict(drift=drift,parts={k:predict(*args,w) for k,args in cache[key].items()})
                previous=w
        cache.clear()
        out[task+'/first']=dict(drift=0.,parts={k:predict(*encode([r['text'] for r in rows],
            source['alphabet'],source,False,True),np.asarray(source['models']['gate']['g'])) for k,rows in data.items()})
    return dict(data=data,outputs=out)


def score(rows,fit):
    groups={}
    for name,entry in rows['outputs'].items():
        task=name.split('/')[0]
        metrics={}
        for part,detail in entry['parts'].items():
            case=rows['data'][part]
            pred=list(map(int,detail['pred']))
            gold=[r[task] for r in case]
            bad=[i for i,(a,b) in enumerate(zip(pred,gold,strict=True)) if a!=b]
            metrics[part]=dict(n=len(case),errors=len(bad),forced=sum(gold[i]==2 for i in bad),
                refused=sum(pred[i]==2 for i in bad),quartets=len(case)//4-len({i//4 for i in bad}),
                flips=sum(pred[i]!=pred[i+1] for i in range(0,len(case),2)),
                ties=detail['side'].count('='),
                wrongSide=sum(c!='=' and c!=('L' if (i%2==0)==(task=='normal') else 'R')
                              for i,c in enumerate(detail['side'])))
        groups[name]=metrics
    checks={}
    for task in TASKS:
        for order in ('AB','BA'):
            prefix=task+'/'+order+'/'
            def total(method,step):
                parts=['old']+[s+suffix for s in order[:step] for suffix in ('','Tail')]
                if step==2:
                    parts+=['mixA','mixB']
                return sum(groups[prefix+method+'/'+str(step)][p]['errors'] for p in parts)
            checks[task+'/'+order]=all(total(MAIN,i)==0 and rows['outputs'][prefix+MAIN+'/'+str(i)]['drift']<=1e-8
                for i in (1,2)) and min(total('single',2),total('direct',2))>0
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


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
    print('Checked sequential retention',doc['checks'],doc['keep'])
