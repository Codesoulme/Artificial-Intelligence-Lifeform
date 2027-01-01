"""Score once/twice recheck rules at question checkpoints across clean feedback and four damaged channels."""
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
            for index in range(MAPS if condition=='noisy' else 1):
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
                            live=int(live),extra=int(extra),skipped=int(np.sum(doc['conflicts'])))
    return rows


def score(rows):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {c:{str(m):{r:{str(k):rows[f'{seed}/{c}/{m}/{r}/{k}'] for k in CHECKS} for r in RULES}
                    for m in range(MAPS if c=='noisy' else 1)} for c in CONDITIONS}
        groups[str(seed)] = data
        integrity = all(data[c][str(m)][r]['32']['missing']==0 and data[c][str(m)][r]['32']['extra']==0 and data[c][str(m)][r]['32']['live']==192
                        for c in CONDITIONS for m in range(MAPS if c=='noisy' else 1) for r in RULES)
        once32 = [data['noisy'][str(m)]['once']['32']['pairs'] for m in range(MAPS)]
        twice32 = [data['noisy'][str(m)]['twice']['32']['pairs'] for m in range(MAPS)]
        clean32 = data['clean']['0']['once']['32']['pairs']
        gain32 = sum(twice32)>=sum(once32)+20*MAPS
        majority = sum(t>o for t,o in zip(twice32,once32))>=3
        tolerance = sum(twice32)*10>=9*MAPS*clean32
        clean_equiv = (data['clean']['0']['twice']==data['clean']['0']['once']
                       and data['clean']['0']['twice']['32']['skipped']==0)
        checks[str(seed)] = dict(integrity=integrity,gain32=gain32,majority=majority,tolerance=tolerance,clean_equiv=clean_equiv)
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
    print('Scored recheck studies',doc['keep'])
