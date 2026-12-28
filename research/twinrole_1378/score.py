"""Score paired counterfactuals separately from branch interventions."""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
from train import ROOT, SEEDS, answer, infer, digest, read, save


def top(step, index):
    return np.asarray(step['reads'][index]['score'])[:6].sum(1).argmax(1).tolist()


def inspect(step, index, target):
    n = len(target)
    row = step['reads'][index]
    guess = top(step, index)[:n]
    stats = step['stats'][index]
    faults = sum(x != y for x, y in zip(guess, target, strict=True))
    faults += int(guess != row['reverse'][:n] or max(row['scoreGap'], row['coverGap']) > 1e-6)
    faults += sum(float(np.mean(x)) <= .99 for x in row['coverage'][:n])
    assert set(stats) == {'m2.', 'm4.'}
    for z in stats.values():
        faults += int(z['rank'] != n or max(z['current'], z['spill']) > 1e-6)
    return faults


def flatten(answers):
    return answers['single'] + answers['nested']


def contrast(expected, observed, alt_expected, alt_observed):
    counts = Counter(affected=0, correct=0, stable=0, intact=0)
    for first, second, x, y in zip(expected, alt_expected, observed, alt_observed, strict=True):
        changed = first != second
        counts['affected' if changed else 'stable'] += 1
        if first == x and second == y:
            counts['correct' if changed else 'intact'] += 1
    return dict(counts)


def evaluate(fit, root=ROOT/'results'):
    questions = fit['questions']['single'] + fit['questions']['nested']
    results = {}
    for seed in map(str, SEEDS):
        data = read(root/(seed+'.json.gz'))
        steps = data['steps']
        cases = []
        pairs = []
        for j, h in enumerate(fit['histories']):
            reference = infer(h['checked'], h['reports'])
            target = h['later'] + reference
            memory = top(steps[-1], j)
            variants = dict(active=memory, table=target,
                            pooled=h['later'] + infer(h['checked'], h['reports'], True),
                            current=h['later'] + infer(h['later'], h['reports']),
                            first=h['later'] + [0]*3, second=h['later'] + [1]*3)
            predictions = {k: [answer(v,q) for q in questions] for k,v in variants.items()}
            assert predictions['active'] == flatten(data['answers'][j])
            expected = predictions['table']
            metrics = {}
            for method, values in predictions.items():
                hits = [a == b for a,b in zip(values, expected, strict=True)]
                metrics[method] = dict(roles=sum(x == y for x,y in zip(variants[method][3:],reference)),
                                       single=sum(hits[:18]), nested=sum(hits[18:]))
            faults = reads = 0
            ideal = h['checked'] + reference
            for i, step in enumerate(steps):
                if i >= 6:
                    ideal[i-6] = h['later'][i-6]
                known = ideal[:i+1]
                faults += inspect(step, j, known)
                reads += len(known)
            flips = []
            for i, branch in enumerate(data['branches']):
                alternate = target.copy()
                alternate[3+i] ^= 1
                faults += inspect(branch, j, alternate)
                reads += 6
                goal = [answer(alternate,q) for q in questions]
                flips.append(contrast(expected,predictions['active'],goal,flatten(branch['answers'][j])))
            cases.append(dict(memory=memory, reference=reference, metrics=metrics, flips=flips,
                              reads=reads, faults=faults))
            if j % 2:
                pairs.append({m: contrast(previous['table'],previous[m],expected,v) for m,v in predictions.items()})
            previous = predictions
        results[seed] = dict(cases=cases, pairs=pairs)
    return results


def score(rows, fit):
    assert len(fit['histories']) == 8 and len(fit['questions']['nested']) == 108
    groups = {}
    checks = {}
    for seed, data in rows.items():
        cases = data['cases']
        methods = list(cases[0]['metrics'])
        def summed(records):
            return {key: sum(row[key] for row in records) for key in records[0]}
        metrics = {m: summed([case['metrics'][m] for case in cases]) for m in methods}
        pairs = {m: summed([pair[m] for pair in data['pairs']]) for m in methods}
        flips = summed([f for case in cases for f in case['flips']])
        faults = sum(case['faults'] for case in cases)
        reads = sum(case['reads'] for case in cases)
        groups[seed] = dict(metrics=metrics, pairs=pairs, flips=flips, faults=faults, reads=reads)
        checks[seed+'/read'] = reads == 456 and faults == 0
        checks[seed+'/roles'] = metrics['active'] == dict(roles=24, single=144, nested=864)
        checks[seed+'/twins'] = all(p['active']['correct'] == p['active']['affected'] > 0 and
                                   p['active']['intact'] == p['active']['stable'] > 0 for p in data['pairs'])
        checks[seed+'/branch'] = all(f['correct'] == f['affected'] > 0 and f['intact'] == f['stable'] > 0
                                     for case in cases for f in case['flips'])
        checks[seed+'/gain'] = all(metrics['active']['nested'] > metrics[m]['nested']
                                   for m in ('current','first','second','pooled'))
    return dict(groups=groups, checks=checks, keep=all(checks.values()))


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
    print('Checked counterfactual pairs',doc['keep'])
