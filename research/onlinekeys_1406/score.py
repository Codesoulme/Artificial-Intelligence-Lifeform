"""Score recovered latent assignments and tree responses independently of teaching."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,MODES,CUTS,SEEDS,read,save,digest,task,answer,streams,prob


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        raw = read(root/f'{seed}.json.gz')
        order,cases = streams(seed)
        assert raw['order']==order.tolist()
        truth = np.stack([case[0]%4 for case in cases],1)
        for name in MODES:
            last = None
            for t in CUTS:
                if name=='batch':
                    p = np.array(raw['batch'][str(t)])
                elif name=='blank':
                    p = np.full((16,4,8,4),.25)
                else:
                    p = prob(np.array(raw['traces'][name][str(t)]))
                pred = p.argmax(3)
                match = pred==truth
                exact = match.all(2)
                row = dict(ok=int(match.sum()),full=int(exact.sum()),allfour=int(exact.all(1).sum()),
                    sure=int((p.max(3)>=.95).sum()),wrong=int(((p.max(3)>=.95)&~match).sum()),
                    lost=0 if last is None else int((last&~exact).sum()),correct=0,pairs=0)
                for j in range(4):
                    test = task(seed,j)
                    hit = answer(test,pred[:,j])==answer(test,truth[:,j])
                    row['correct'] += int(hit.sum())
                    row['pairs'] += int((hit[:,:32]&hit[:,32:]).sum())
                last = exact
                rows[f'{seed}/{name}/{t}'] = row
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        g = {name:rows[f'{seed}/{name}/24'] for name in MODES}
        groups[str(seed)] = g
        z = g[MAIN]
        checks[str(seed)] = dict(recover=z['full']>=60 and z['correct']>=4000,
            caution=z['wrong']==z['lost']==0,control=z['full']>max(g[k]['full'] for k in ('blank','random','shuffle')),
            gap=z['full']>=g['exact']['full']-1 and z['full']>=g['batch']['full']-4)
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
