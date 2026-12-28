"""Evaluate identification and actual answer correctness separately."""
from pathlib import Path
from itertools import combinations
import sys
import time
from train import ROOT,MAIN,RULES,TASKS,MODES,archive,read,digest,save


def evaluate(fit):
    data=archive('query_1274','decisions.json.gz')
    result={}
    for name,spec in fit.items():
        n,cue=name.split('/')
        keys=sorted(k for k,r in data.items() if r['cue']==cue)
        assert len(keys)==1008
        votes=[[data[key][n]['votes'][r] for key in keys] for r in RULES]
        for mode in MODES:
            a=result[name+'/'+mode]={}
            paths=spec[mode]['paths']
            a['pairs']=[]
            for i,j in combinations(range(len(RULES)),2):
                if j not in paths[RULES[i]]['kept']:
                    continue
                k=next((idx for idx in range(len(keys)) if votes[i][idx]!=votes[j][idx]),None)
                a['pairs'].append(dict(pair=[i,j],first=keys[k] if k is not None else None))
            for task in TASKS:
                r=a[task]=dict(wrong=[],false=[],unresolved=[])
                for idx,key in enumerate(keys):
                    pred={votes[j][idx] for j in paths[task]['kept']}
                    if len(pred)!=1:
                        r['unresolved'].append(key)
                        value=None
                    else:
                        value=pred.pop()
                    if value!=data[key]['truth'][task]:
                        r['wrong'].append(key)
                        if value is not None:
                            r['false'].append(key)
    return result


def score(rows,fit):
    groups={}
    checks={}
    for name,spec in fit.items():
        for mode in MODES:
            paths=spec[mode]['paths']
            data=rows[name+'/'+mode]
            leaves={tuple(paths[r]['kept']) for r in RULES}
            g=groups[name+'/'+mode]=dict(questions=432 if mode=='original' else len(spec['keys'])-(432 if mode=='generated' else 0),
                future=0 if mode=='original' else spec['future'],classes=len(leaves),separated=351-len(data['pairs']),
                split=sum(p['first'] is not None for p in data['pairs']))
            for field in ('wrong','false','unresolved'):
                g[field]=sum(len(data[t][field]) for t in TASKS)
            for label,targets in [('rules',RULES),('tasks',TASKS)]:
                routes=[paths[t]['trace'] for t in targets]
                counts=[sum(mode=='generated' or i>=432 for i,a,bit in route) for route in routes]
                g[label]=dict(maxDepth=max(map(len,routes)),asked=sum(map(len,routes)),created=sum(counts),
                              withNew=sum(x>0 for x in counts))
            orig=spec['original']['paths']
            g['rescue']=sum(any(row['first'] is not None and j in row['pair']
                            for row in rows[name+'/original']['pairs']) and
                            set(paths[r]['kept'])<set(orig[r]['kept']) for j,r in enumerate(RULES))
        main=groups[name+'/mixed']
        checks[name]=(groups[name+'/original']['split']>0 and main['rules']['withNew']>0
                      and main['split']==main['wrong']==main['unresolved']==0)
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
    print('Checked compositional inquiries',doc['checks'],doc['keep'])
