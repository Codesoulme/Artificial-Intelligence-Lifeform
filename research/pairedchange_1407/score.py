"""Score recovered latent assignments and tree responses independently of teaching."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,MODES,CUTS,SEEDS,read,save,digest,task,answer,streams,prob


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        doc = read(root/f'{seed}.json.gz')
        for branch in ('static','change'):
            order,_,_,base,post,target = streams(seed,branch=='change')
            assert doc['order']==order.tolist()
            edited = base!=target
            affected = edited.any(2)
            for name in MODES:
                start = None
                for t in CUTS:
                    truth = base if t==24 else post
                    p = prob(np.asarray(doc['traces'][branch][name][str(t)]))
                    table = p.argmax(-1)
                    if start is None:
                        start = table.copy()
                    exact = table==truth
                    perfect = exact.all(2)
                    row = dict(full=int(perfect.sum()),affected=int(perfect[affected].sum()),
                        edited=int(exact[edited].sum()),untouched=int(exact[~edited].sum()),
                        damage=int(((start==base)&~edited&~exact).sum()),
                        wrong=int(((p.max(-1)>=.95)&~exact).sum()),
                        confident=int((p.max(-1)>=.95).sum()),correct=0,pairs=0)
                    for j in range(4):
                        test = task(seed,j)
                        match = answer(test,table[:,j])==answer(test,truth[:,j])
                        row['correct'] += int(match.sum())
                        row['pairs'] += int((match[:,:32]&match[:,32:]).sum())
                    rows[f'{seed}/{branch}/{name}/{t}'] = row
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        g = {b+'/'+m:rows[f'{seed}/{b}/{m}/48'] for b in ('change','static') for m in MODES}
        groups[str(seed)] = g
        a,u = g['change/local'],g['static/local']
        checks[str(seed)] = dict(recover=a['affected']>=15 and a['correct']>=4000,
            preserve=u['full']>=63 and a['untouched']>=447 and a['damage']<=1,
            safe=a['wrong']==u['wrong']==0,
            early=rows[f'{seed}/change/local/36']['edited']>rows[f'{seed}/change/accumulate/36']['edited'],
            comparison=a['full']>=g['change/global']['full'] and u['full']>=g['static/global']['full'])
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
