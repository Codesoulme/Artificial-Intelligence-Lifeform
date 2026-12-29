"""Check semantic recovery and damage relative to the original readout."""
from collections import Counter
from pathlib import Path
import sys
import time
import numpy as np
from train import ROOT,MAIN,MODES,WRITES,SEEDS,read,save,digest,archive,task,answer
from learnupdate_1395.train import worlds


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        raw = read(root/f'{seed}.json.gz')
        logs = archive(f'{seed}.json.gz')
        blank = np.array(logs['initial']['scores']).argmax(2)
        taught = np.array(archive('fit.json')['targets'][str(seed)])
        gold = [worlds(21000000+seed+100*j,4)[0]%4 for j in (0,1)]
        tests = [task(seed,j) for j in (0,1)]
        for kind in WRITES:
            target = blank.copy()
            panel = raw['results'][kind]
            for i,outputs in enumerate(panel['steps']):
                start = 8*(i%2)
                target[:,start:start+8] = taught[i]
                n = 8 if i==0 else 16
                orig = np.asarray(logs['results'][kind]['history'][i]['scores']).argmax(2)
                assert orig.tolist()==outputs['native']
                for m in MODES:
                    v = np.asarray(outputs[m])
                    ok = v[:,:n]==target[:,:n]
                    was = orig[:,:n]==target[:,:n]
                    counts = dict(taught=int(ok.sum()),changed=int((v[:,n:]!=blank[:,n:]).sum()),
                        saved=int((ok&~was).sum()),lost=int((~ok&was).sum()),
                        mismatch=sum(int((v[:,:n]==np.roll(target[:,:n],d,axis=0)).sum()) for d in range(1,16)))
                    if i==2:
                        counts.update(full=0,answers=0,pairs=0)
                        for j in (0,1):
                            table = v[:,8*j:8*j+8]
                            actual = answer(tests[j],table)
                            assert panel['answers'][m][j]==actual.tolist()
                            hit = actual==answer(tests[j],gold[j])
                            counts['full'] += int((table==gold[j]).all(1).sum())
                            counts['answers'] += int(hit.sum())
                            counts['pairs'] += int(hit.reshape(16,2,32).all(1).sum())
                    rows[f'{seed}/{kind}/{m}/{i}'] = counts
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        data = {}
        for kind in WRITES:
            for m in MODES:
                prefix = f'{seed}/{kind}/{m}/'
                last = rows[prefix+'2'].copy()
                last['damage'] = sum(rows[prefix+str(i)]['changed'] for i in range(3))
                data[kind+'/'+m] = last
        groups[str(seed)] = data
        z = data['joint/learn']
        checks[str(seed)] = dict(full=z['full']>=30,task=z['answers']>=1946,
            intact=z['damage']<=data['joint/native']['damage'],
            gain=all(z['taught']>data['joint/'+m]['taught'] for m in ('native','delta','shuffle')),
            signal=z['taught']*15>z['mismatch'])
    return dict(groups=groups,checks=checks,keep=all(all(r.values()) for r in checks.values()))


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
