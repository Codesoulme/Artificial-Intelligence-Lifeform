"""Post-hoc finite-sample bound. This file never trains or changes a tested policy."""
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from audit import NAMES, record, scalar, short
import numpy as np


def decisions(fit, c, h):
    bits = list(map(int,bin(h)[3:]))
    actions = [int(scalar(fit[name]['weights'],c,short(bits) if name.endswith('_short') else bits)>=0) for name in NAMES[:6]]
    model = fit['mixed']
    actions.extend([int(2*model['yes'][c][h]>=model['count'][c][h]),h%2])
    return actions


def bound(count, target):
    # Exact weighted minimum over every deterministic rule on these finite keys.
    # An aggregate budget violation proves at least one constituent budget is exceeded.
    a = np.asarray(list(count.values()),dtype=np.int64)
    assert a.shape[1:]==(3,2)
    best = None
    for stable in (1,2,4,8):
        for changed in (1,2,4,8,16):
            for restored in (1,2,4,8,16):
                weights = [stable,changed,restored]
                costs = (a*np.asarray(weights)[None,:,None]).sum(1)
                lower = int(costs.min(1).sum())
                cap = sum(v*w for v,w in zip(target,weights))
                if best is None or (lower-cap)*best['cap'] > (best['minimum']-best['cap'])*cap:
                    best = dict(weights=weights,minimum=lower,cap=cap,gap=lower-cap)
    w = best['weights']
    assert sum(min(sum(w[j]*row[j][v] for j in range(3)) for v in (0,1)) for row in count.values()) == best['minimum']
    return best


def main(dest):
    report = json.loads((dest/'report.json').read_bytes())
    fit = report['fit']
    assert len(report['seeds'])==128
    acts = {(c,h):decisions(fit,c,h) for c in (0,1) for h in range(1,32)}
    diffs = {m:[list(k) for k,v in acts.items() if v[4]!=v[i]] for i,m in enumerate(NAMES[:8])}
    buckets = [defaultdict(lambda:[[0,0] for _ in range(3)]) for _ in range(2)]
    attributions = defaultdict(lambda:[0,0,0,0])
    check = np.zeros((3,8),int)
    disagreement = np.zeros(8,int)
    examples = {}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        worlds = {s:json.loads(next(f)) for s in report['seeds']}
        for line in f:
            key,s,answers,codes,packed,detail = json.loads(line)
            lag,arm = key.split('/')
            lag = int(lag)
            w = worlds[s]
            cut = w['cut']
            end = cut+int(arm) if arm.isdigit() else 32
            group = 0 if arm=='keep' else 1 if arm=='both' else 2
            seen = [False,False]
            for t,row in enumerate(w['votes']):
                j = t-lag
                if j>=end:
                    seen[record(w['votes'][j][w['query'][j]])[0]] = True
                for i,votes in enumerate(row):
                    c,m = record(votes)
                    k = c,codes[t][c]
                    choices = acts[k]
                    for ix,v in enumerate(choices):
                        disagreement[ix] += int(v!=choices[4])
                    if group==1 and not cut<=t<cut+8:
                        continue
                    if group==2 and not (end<=t<end+8 and seen[c]):
                        continue
                    target = int((m==w['keep'][t][i]) ^ (group==1))
                    for counts,feature in zip(buckets,[k,(*k,codes[t][1-c])]):
                        counts[feature][group][target] += 1
                    check[group] += np.not_equal(choices,target)
                    if group==2:
                        x = attributions[k]
                        x[0] += 1
                        x[1] += int(choices[4]!=target and choices[7]==target)
                        x[2] += int(choices[4]==target and choices[7]!=target)
                        x[3] += int(choices[4]!=target)
                    examples.setdefault((k,group,target),[key,s,t,i,codes[t]])
    for group,arm in enumerate(('keep','both')):
        expected = sum(np.array(report['totals'][f'{lag}/{arm}'][0][1:9]) for lag in (1,3,5))
        assert np.array_equal(check[group],expected)
    assert check[2].tolist()==report['seen'][1:9]
    assert sum(x[1]-x[2] for x in attributions.values())==check[2,4]-check[2,7]
    target = [int(check[0,4]),int(check[1,2]),int(check[2,7])]
    original = [int(check[0,2]),*target[1:]]
    results = {}
    for label,budget in [('preserve_mixed_stability',target),('plain_stability',original)]:
        results[label] = dict(target=budget,single=bound(buckets[0],budget),joint=bound(buckets[1],budget))
    def keyed(data):
        return {','.join(map(str,k)):v for k,v in data.items()}
    obj = dict(groups=['keep','both_window','observed_recovery'],by_method=check.tolist(),
               actions=keyed(acts),different_codes=diffs,different_answers=disagreement.tolist(),
               counts=keyed(buckets[0]),joint_counts=keyed(buckets[1]),attribution=keyed(attributions),bounds=results,
               examples={','.join(map(str,(*k,g,v))):e for (k,g,v),e in examples.items()},
               source=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest())
    with (dest/'alias.json').open('x',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')
    print(results, 'decision disagreements',disagreement.tolist())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main(Path(sys.argv[1]))
