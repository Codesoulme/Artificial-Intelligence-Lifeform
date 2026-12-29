"""Measure retrieval, abstention, unregistered interference and task answers separately."""
from collections import Counter
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,MODES,ORDER,SEEDS,read,save,digest,task,answer,worlds,decode


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        raw = read(root/f'{seed}.json.gz')
        amp = raw['stats']['amplitude']
        initial = np.array(raw['initial']['scores'])
        initial_rev = np.array(raw['initial']['reverse'])
        blank = initial.argmax(2)
        targets = blank.copy()
        for i,entry in enumerate(raw['history']):
            idx = 8*ORDER[i]
            targets[:,idx:idx+8] = fit['targets'][str(seed)][i]
            n = 8 if i==0 else 16
            result = decode(initial,np.array(entry['scores']),amp)
            assert result==entry['readout']
            rev = decode(initial_rev,np.array(entry['reverse']),amp)
            flag = np.array(result['present'])
            for mode in MODES:
                v = np.array(result[mode])
                row = dict(ok=int((v[:,:n]==targets[:,:n]).sum()),
                    blank=int((v[:,n:24]!=blank[:,n:24]).sum()),
                    outside=int((v[:,24:]!=blank[:,24:]).sum()),
                    reverse=int((v!=rev[mode]).sum()))
                if mode==MAIN:
                    row.update(seen=int(flag[:,:n].sum()),empty=int(flag[:,n:24].sum()),
                        extra=int(flag[:,24:].sum()),unstable=int((flag!=rev['present']).sum()))
                rows[f'{seed}/{mode}/stage{i}'] = row
        clean = decode(initial,np.array(raw['erased']['scores']),amp)
        back = decode(initial_rev,np.array(raw['erased']['reverse']),amp)
        rows[f'{seed}/{MAIN}/clear'] = dict(erased=int(np.sum(clean['present'])+np.sum(back['present'])),
            reset=int((np.array(clean[MAIN])!=blank).sum()),peak=max(max(r['relative']) for r in raw['history']))
        for j in (0,1):
            solution = worlds(23000000+seed+100*j,4)[0]%4
            which = slice(j*8,j*8+8)
            tests = task(seed,j)
            gold = answer(tests,solution)
            direct = answer(tests,targets[:,which])
            for mode in MODES:
                table = np.array(result[mode])[:,which]
                pred = answer(tests,table)
                assert pred.tolist()==raw['answers'][mode][j]
                hits = pred==gold
                rows[f'{seed}/{mode}/test{j}'] = dict(full=int((table==solution).all(1).sum()),
                    correct=int(hits.sum()),pairs=int(hits.reshape(16,2,32).all(1).sum()),
                    changed=int((pred!=direct).sum()),direct=int((direct==gold).sum()))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {m:Counter() for m in MODES}
        for key,r in rows.items():
            number,mode,_ = key.split('/')
            if int(number)==seed:
                data[mode].update(r)
        groups[str(seed)] = data
        z = data[MAIN]
        checks[str(seed)] = dict(recall=z['ok']==z['seen']==640,scope=z['empty']==z['extra']==0,
            stable=z['reverse']==z['unstable']==z['erased']==z['reset']==0,
            budget=z['peak']<=.800001,transfer=z['full']>=30 and not z['changed'],
            advantage=z['full']>max(data['native']['full'],data['shift']['full']))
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
