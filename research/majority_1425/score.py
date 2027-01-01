"""Score single-slot feedback against three-slot majority voting across clean and three damage rates."""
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
    return rows


def score(rows):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {c:{str(m):{r:{str(k):rows[f'{seed}/{c}/{m}/{r}/{k}'] for k in CHECKS} for r in RULES}
                    for m in range(1 if c=='clean' else MAPS)} for c in CONDITIONS}
        groups[str(seed)] = data
        integrity = all(data[c][str(m)][r]['32']['missing']==0 and data[c][str(m)][r]['32']['extra']==0
                        and data[c][str(m)][r]['32']['live']==192
                        for c in CONDITIONS for m in range(1 if c=='clean' else MAPS) for r in RULES)
        def total(condition,rule):
            return sum(data[condition][str(m)][rule]['32']['pairs'] for m in range(MAPS))
        clean_single = data['clean']['0']['single']['32']['pairs']
        clean_triple = data['clean']['0']['triple']['32']['pairs']
        checks[str(seed)] = dict(integrity=integrity,
            gain_d2=total('d2','triple')>=total('d2','single')+10*MAPS,
            gain_d4=total('d4','triple')>=total('d4','single')+10*MAPS,
            gain_d8=total('d8','triple')>=total('d8','single')+10*MAPS,
            clean_cost=clean_triple>=clean_single-10)
    return dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))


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
    print('Scored majority studies',doc['keep'])
