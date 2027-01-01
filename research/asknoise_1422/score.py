"""Score the 512-pair test at each feedback checkpoint for every rule and feedback condition."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,read,save,digest,SEEDS,METHODS,CONDITIONS,CHECKS,scenario,answers,labels


def evaluate(root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        _,truth,roles,_,_,queries = scenario(seed)
        correct = answers(truth,np.tile(roles[384:],(2,1,1)),queries)
        changing = correct[:32]!=correct[32:]
        code = labels(seed+500000)
        for condition in CONDITIONS:
            for method in METHODS:
                doc = read(root/f'{seed}-{condition}-{method}.json.gz')
                assert doc['seed']==seed and doc['method']==method and doc['condition']==condition
                assert doc['checks']==list(CHECKS)
                for index,ckpt in enumerate(doc['checks']):
                    names = doc['states'][index]['names']
                    live = sum(1 for i in range(16) for j in range(3) for key in names[i][j] if key in code[i][j][:4])
                    extra = sum(1 for i in range(16) for j in range(3) for key in names[i][j] if key not in code[i][j][:4])
                    result = np.asarray(doc['predictions'][index])
                    ok = result==correct
                    pair = ok[:32]&ok[32:]
                    rows[f'{seed}/{condition}/{method}/{ckpt}'] = dict(size=int(doc['sizes'][index]),
                        right=int(ok.sum()),pairs=int(pair.sum()),changed=int(changing.sum()),
                        hit=int((pair&changing).sum()),missing=int((result<0).sum()),
                        live=int(live),extra=int(extra),damaged=int(np.sum(doc['applied'])))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {c:{m:{str(k):rows[f'{seed}/{c}/{m}/{k}'] for k in CHECKS} for m in METHODS} for c in CONDITIONS}
        groups[str(seed)] = data
        a32n = data['noisy']['active']['32']['pairs']
        c32n = max(data['noisy']['random']['32']['pairs'],data['noisy']['first']['32']['pairs'])
        a24n = data['noisy']['active']['24']['pairs']
        c24n = max(data['noisy']['random']['24']['pairs'],data['noisy']['first']['24']['pairs'])
        a24c = data['clean']['active']['24']['pairs']
        c24c = max(data['clean']['random']['24']['pairs'],data['clean']['first']['24']['pairs'])
        a32c = data['clean']['active']['32']['pairs']
        integrity = all(data[c][m]['32']['missing']==0 and data[c][m]['32']['extra']==0 and data[c][m]['32']['live']==192
                        for c in CONDITIONS for m in METHODS)
        checks[str(seed)] = dict(integrity=integrity,lead32_noisy=a32n>=c32n+24,lead24_noisy=a24n>=c24n+24,
                                 lead24_clean=a24c>=c24c+24,tolerance=a32n*10>=9*a32c)
    return dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    source=Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results'
    out=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
    model=read(source/'fit.json')
    rows=evaluate(source)
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        save(out,'decisions.json.gz',rows)
        save(out,'score.json',doc)
        save(out,'score-time.json',dict(ns=duration))
    print('Scored damaged-feedback studies',doc['keep'])
