"""Separate writing and reading errors by replacing each side with the supplied structure."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,read,save,digest,SEEDS,MAIN,MODES,scenario,answers


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        doc = read(root/f'{seed}.json.gz')
        _,truth,roles,_,_,queries = scenario(seed)
        test = np.tile(roles[384:],(2,1,1))
        correct = answers(truth,test,queries)
        informative = correct[:32]!=correct[32:]
        base = np.argmax(doc['structured'],axis=-1)
        for name in MODES:
            record = doc[name]
            picked = np.asarray(record['roles'])
            parsed = np.tile(picked[384:],(2,1,1))
            table = np.argmax(record['scores'],axis=-1)
            hit = picked==roles
            row = dict(room=int(hit[:,:,0].sum()),lamp=int(hit[:,:,1].sum()),
                left=int(hit[:,:,2].sum()),right=int(hit[:,:,3].sum()),
                teach=int(hit[:384].all(2).sum()),query=int(hit[384:].all(2).sum()),
                full=int((table==truth).all(2).sum()),direct=int((base==truth).all(2).sum()))
            row.update(colocated=int((picked[:384,:,2]==picked[:384,:,3]).sum()),
                       changed=int(informative.sum()))
            row['reversed'] = int((picked==roles[:,:,[0,1,3,2]]).all(2).sum())
            pair_code = np.zeros_like(informative,dtype=int)
            for key,memory,question in [('both',table,parsed),('write',table,test),('read',base,parsed),
                                        ('control',base,test),('perfect',truth,parsed)]:
                ok = answers(memory,question,queries)==correct
                row[key] = int(ok.sum())
                pair = ok[:32]&ok[32:]
                row[key+'Pairs'] = int(pair.sum())
                row[key+'Changed'] = int((pair&informative).sum())
                pair_code += {'both':1,'write':2,'read':4,'control':8,'perfect':0}[key]*pair
            row['paths'] = np.bincount(pair_code.ravel(),minlength=16).tolist()
            rows[f'{seed}/{name}'] = row
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {m:rows[f'{seed}/{m}'] for m in MODES}
        groups[str(seed)] = data
        gates = {}
        for stem in ('read','look','long'):
            key0,key1 = (stem+suffix+'_'+MAIN for suffix in ('0','1'))
            for key in (key0,key1):
                z = data[key]
                gates[key] = (z['teach']>=6070 and z['query']>=506 and z['full']>=60 and
                              z['bothPairs']>=490 and z['bothPairs']>=z['controlPairs']-10 and
                              100*z['bothChanged']>=95*z['changed'])
        for method in ('fixed','tiedshared','shuffle'):
            def changed(m):
                return sum(data[style+'_'+m]['bothChanged'] for style in ('read1','look0','long0','long1'))
            gates['over_'+method] = changed(MAIN)>changed(method)
        checks[str(seed)] = gates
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
