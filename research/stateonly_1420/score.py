"""Re-score replies without the teaching history or a reader process."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,read,save,digest,SEEDS,MODES,MAIN,scenario,answers


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        doc = read(root/f'{seed}.json.gz')
        _,truth,roles,_,_,queries = scenario(seed)
        correct = answers(truth,np.tile(roles[384:],(2,1,1)),queries)
        changing = correct[:32]!=correct[32:]
        for name in MODES:
            result = np.asarray(doc['predictions'][name])
            ok = result[:64]==correct
            pair = ok[:32]&ok[32:]
            rows[f'{seed}/{name}'] = dict(size=doc['size'],right=int(ok.sum()),pairs=int(pair.sum()),
                changed=int(changing.sum()),hit=int((pair&changing).sum()),missing=int((result[:64]<0).sum()),
                rejected=int((result[64:]<0).sum()))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {m:rows[f'{seed}/{m}'] for m in MODES}
        groups[str(seed)] = data
        z = data[MAIN]
        checks[str(seed)] = dict(repeat=z==data['continuous']==data['repeat'],
            accuracy=z['pairs']>=490 and 100*z['hit']>=95*z['changed'],
            known=z['missing']==0 and z['rejected']==512 and data['empty']['missing']==1024,
            dependence=all(z['pairs']>=data[m]['pairs']+200 for m in ('zero','other','rotate')))
    return dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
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
    print('Scored transfer',doc['keep'])
