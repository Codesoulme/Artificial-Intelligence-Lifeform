"""Held-back decisions and per-path errors using frozen votes, including empty feedback."""
from collections import defaultdict
from pathlib import Path
import sys
import time
from train import ROOT,MAIN,PRIOR,archive,read,digest,save


def mappings(fit,prior):
    result={}
    for path,row in fit.items():
        n,cue,size,task=path.split('/')
        rules=prior[n][cue][size]['rules']
        for method,series in row.items():
            for event,r in series.items():
                result[path+'/'+method+'/'+event]=[rules[k] for k in r['kept']]
    return result


def evaluate(fit):
    data=archive('query_1274','decisions.json.gz')
    rules=mappings(fit,archive('query_1274','fit.json'))
    rows={}
    for path,allowed in rules.items():
        n,cue,size,task,method,event=path.split('/')
        wrong=[]
        false=[]
        unknown=[]
        count=0
        for k,r in data.items():
            if r['cue']!=cue:
                continue
            count+=1
            y=r['truth'][task]
            votes={r[n]['votes'][cond] for cond in allowed}
            if len(votes)==1:
                a=votes.pop()
            else:
                unknown.append(k)
                a=None
            if a!=y:
                wrong.append(k)
                if a is not None:
                    false.append(k)
        assert count==1008
        rows[path]=dict(n=count,rules=allowed,wrong=wrong,false=false,unresolved=unknown)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for name,row in fit.items():
        n,cue,size,task=name.split('/')
        current=groups[name]={}
        for method,entries in row.items():
            current[method]={}
            for event,state in entries.items():
                a=rows[f'{name}/{method}/{event}']
                current[method][event]=dict(n=state.get('n',int(event) if event.isdigit() else 0),
                    received=state.get('received',state.get('n')),kept=len(a['rules']),
                    **{k:len(a[k]) for k in ('wrong','false','unresolved')})
        if size=='small':
            def valid(v,bound):
                return bool(v['n']<=bound and v['kept'] and v['wrong']==v['unresolved']==0)
            checks[name]=valid(current['single']['clean'],2) and all(valid(v,6) for v in current['triple'].values())
    for n in MAIN:
        checks[n+'-impact']=any(v['false']>0 for name,r in groups.items() if name.startswith(n+'/') and '/small/' in name
                                for case,v in r['single'].items() if case!='clean')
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
    print('Checked feedback interventions',doc['checks'],doc['keep'])
