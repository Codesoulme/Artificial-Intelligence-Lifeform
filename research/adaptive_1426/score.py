"""Score single, fixed triple, and conflict-triggered adaptive re-query across clean and three damage rates."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,read,save,digest,SEEDS,RULES,CONDITIONS,MAPS,CHECKS,scenario,answers,labels


def evaluate(root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        _,truth,roles,_,_,queries = scenario(seed)
        correct = answers(truth,np.tile(roles[384:],(2,1,1)),queries)
        changing = correct[:32]!=correct[32:]
        code = labels(seed+500000)
        for condition in CONDITIONS:
            for index in range(1 if condition=='clean' else MAPS):
                for rule in RULES:
                    doc = read(root/f'{seed}-{condition}-{index}-{rule}.json.gz')
                    assert doc['seed']==seed and doc['rule']==rule and doc['condition']==condition and doc['index']==index
                    assert doc['checks']==list(CHECKS)
                    for ci,ckpt in enumerate(doc['checks']):
                        names = doc['states'][ci]['names']
                        live = sum(1 for i in range(16) for j in range(3) for key in names[i][j] if key in code[i][j][:4])
                        extra = sum(1 for i in range(16) for j in range(3) for key in names[i][j] if key not in code[i][j][:4])
                        result = np.asarray(doc['predictions'][ci])
                        ok = result==correct
                        pair = ok[:32]&ok[32:]
                        rows[f'{seed}/{condition}/{index}/{rule}/{ckpt}'] = dict(size=int(doc['sizes'][ci]),
                            right=int(ok.sum()),pairs=int(pair.sum()),changed=int(changing.sum()),
                            hit=int((pair&changing).sum()),missing=int((result<0).sum()),
                            live=int(live),extra=int(extra))
                    rows[f'{seed}/{condition}/{index}/{rule}/consumed'] = dict(total=int(sum(doc['consumed'])))
    return rows


def score(rows):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {c:{str(m):{r:{k:rows[f'{seed}/{c}/{m}/{r}/{k}'] for k in list(map(str,CHECKS))+['consumed']}
                              for r in RULES}
                    for m in range(1 if c=='clean' else MAPS)} for c in CONDITIONS}
        groups[str(seed)] = data
        def num(condition,index,rule,key,ckpt='32'):
            return data[condition][str(index)][rule][ckpt][key]
        integrity = all(num(c,m,r,'missing')==0 and num(c,m,r,'extra')==0 and num(c,m,r,'live')==192
                        for c in CONDITIONS for m in range(1 if c=='clean' else MAPS) for r in RULES)
        def total(condition,rule):
            return sum(num(condition,m,rule,'pairs') for m in range(MAPS))
        single_total = sum(sum(num(c,m,'single','total','consumed') for m in range(1 if c=='clean' else MAPS))
                           for c in CONDITIONS)
        adaptive_total = sum(sum(num(c,m,'adaptive','total','consumed') for m in range(1 if c=='clean' else MAPS))
                             for c in CONDITIONS)
        triple_total = sum(sum(num(c,m,'triple','total','consumed') for m in range(1 if c=='clean' else MAPS))
                           for c in CONDITIONS)
        checks[str(seed)] = dict(integrity=integrity,
            gain_d2=total('d2','adaptive')>=total('d2','single')+10*MAPS,
            gain_d4=total('d4','adaptive')>=total('d4','single')+10*MAPS,
            gain_d8=total('d8','adaptive')>=total('d8','single')+10*MAPS,
            clean_cost=num('clean',0,'adaptive','pairs')>=num('clean',0,'single','pairs')-10,
            economy=adaptive_total<=2*single_total,
            consumed=dict(single=single_total,triple=triple_total,adaptive=adaptive_total))
    return dict(groups=groups,checks=checks,keep=all(all(v for k,v in d.items() if k!='consumed') for d in checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    source=Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results'
    out=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
    rows=evaluate(source)
    doc=score(rows)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        save(out,'decisions.json.gz',rows)
        save(out,'score.json',doc)
        save(out,'score-time.json',dict(ns=duration))
    print('Scored adaptive studies',doc['keep'])
