"""Score the same 512-pair test at each feedback checkpoint for every selection rule."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,read,save,digest,SEEDS,METHODS,CHECKS,scenario,answers,labels


def evaluate(root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        _,truth,roles,_,_,queries = scenario(seed)
        correct = answers(truth,np.tile(roles[384:],(2,1,1)),queries)
        changing = correct[:32]!=correct[32:]
        code = labels(seed+500000)
        for method in METHODS:
            doc = read(root/f'{seed}-{method}.json.gz')
            assert doc['seed']==seed and doc['method']==method and doc['checks']==list(CHECKS)
            for index,ckpt in enumerate(doc['checks']):
                names = doc['states'][index]['names']
                live = sum(1 for i in range(16) for j in range(3) for key in names[i][j] if key in code[i][j][:4])
                extra = sum(1 for i in range(16) for j in range(3) for key in names[i][j] if key not in code[i][j][:4])
                result = np.asarray(doc['predictions'][index])
                ok = result==correct
                pair = ok[:32]&ok[32:]
                rows[f'{seed}/{method}/{ckpt}'] = dict(size=int(doc['sizes'][index]),
                    right=int(ok.sum()),pairs=int(pair.sum()),changed=int(changing.sum()),
                    hit=int((pair&changing).sum()),missing=int((result<0).sum()),
                    live=int(live),extra=int(extra))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {method:{str(ckpt):rows[f'{seed}/{method}/{ckpt}'] for ckpt in CHECKS} for method in METHODS}
        groups[str(seed)] = data
        a48 = data['active']['48']['pairs']
        c48 = max(data['random']['48']['pairs'],data['first']['48']['pairs'])
        a96 = data['active']['96']['pairs']
        c96 = max(data['random']['96']['pairs'],data['first']['96']['pairs'])
        integrity = all(data[m]['96']['missing']==0 and data[m]['96']['extra']==0 and data[m]['96']['live']==192
                        for m in METHODS)
        checks[str(seed)] = dict(integrity=integrity,gain48=a48>=c48+24,
            efficiency=a96>=461,dominance=a96>=c96+10)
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
    print('Scored choice studies',doc['keep'])
