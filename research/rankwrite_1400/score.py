"""Separate lesson errors, native readback errors and damage to unedited keys."""
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,MODES,ORDER,SEEDS,read,save,digest,task,answer,worlds


def selected(evidence):
    return np.asarray(evidence['scores']).argmax(-1)


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        data = read(root/(str(seed)+'.json.gz'))
        initial = selected(data['initial'])
        lessons = np.asarray(fit['targets'][str(seed)])
        true = [worlds(21000000+seed+100*j,4)[0] for j in (0,1)]
        truth = [np.c_[w[:,:4],w[:,4:]-4] for w in true]
        exams = [task(seed,j) for j in (0,1)]
        for mode in MODES:
            record = data['results'][mode]
            before = initial
            expected = initial.copy()
            for step,side in enumerate(ORDER):
                entry = record['history'][step]
                out = selected(entry)
                target = slice(8*side,8*side+8)
                other = slice(8-8*side,16-8*side)
                expected[:,target] = lessons[step]
                stop = 8 if step==0 else 16
                certificates = entry['certificates']
                floor = [c['zero']['bound'] for c in certificates]
                rows[f'{seed}/{mode}/write{step}'] = dict(
                    single=sum(c['single']>1.001 for c in certificates),
                    excluded=sum(v>1.001 for v in floor),
                    final_excluded=int(step==2)*sum(v>1.001 for v in floor),
                    peak=max(floor),margin=max(c['margin']['bound'] for c in certificates),
                    cycles=max(c[tag]['steps'] for c in certificates for tag in ('zero','margin')),
                    upstream=int((lessons[step]!=truth[side]).sum()),
                    written=int((out[:,target]!=lessons[step]).sum()),
                    accumulated=int((out[:,:stop]!=expected[:,:stop]).sum()),
                    neighbor=int((out[:,other]!=before[:,other]).sum()),
                    checks=int((out[:,16:]!=before[:,16:]).sum()),
                    reverse=int((out!=entry['reversed']).sum()),relative=max(entry['relative']),
                    residual=max(entry['residual']))
                before = out
            final = dict(erased=int((selected(record['erased'])!=initial).sum()),
                reverse=int((initial!=data['initial']['reversed']).sum()+
                    (selected(record['erased'])!=record['erased']['reversed']).sum()))
            rows[f'{seed}/{mode}/reset'] = final
            for j in (0,1):
                which = slice(8*j,8*j+8)
                native = before[:,which]
                stored = expected[:,which]
                correct = answer(exams[j],truth[j])
                prediction = np.array(record['answers'][j])
                assert np.array_equal(prediction,answer(exams[j],native))
                direct = answer(exams[j],stored)
                rows[f'{seed}/{mode}/test{j}'] = dict(
                    direct=int((stored==truth[j]).all(1).sum()),
                    native=int((native==truth[j]).all(1).sum()),
                    same=int((stored==native).all(1).sum()),
                    answers=int((prediction==correct).sum()),
                    pairs=int((prediction==correct).reshape(16,2,32).all(1).sum()),
                    disagreement=int((prediction!=direct).sum()),
                    direct_answers=int((direct==correct).sum()),
                    blank=int((answer(exams[j],initial[:,which])==correct).sum()))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        result = {}
        for mode in MODES:
            group = {}
            for key,row in rows.items():
                if key.startswith(f'{seed}/{mode}/'):
                    for k,v in row.items():
                        group[k] = max(group.get(k,0),v) if k in ('relative','residual','peak','margin','cycles') else group.get(k,0)+v
            result[mode] = group
        groups[str(seed)] = result
        z = result[MAIN]
        checks[str(seed)] = dict(writes=z['written']==z['accumulated']==0,
            intact=z['neighbor']==z['checks']==z['reverse']==z['erased']==0,
            cost=z['relative']<=1.000001,transfer=z['disagreement']==0 and z['native']>=30)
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
