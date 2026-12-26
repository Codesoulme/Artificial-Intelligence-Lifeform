"""Read-only finite-population analysis of single-feedback branches."""
import argparse
from collections import Counter
import gzip
import json
from math import exp, isfinite
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)


def top(z):
    assert len(z) == 4 and all(map(isfinite, z))
    return z.index(max(z))


def prob(z, y):
    return 1/sum(exp(v-z[y]) for v in z)


def margin(z, y):
    return (4*z[y]-sum(z))/3


def quantify(pairs):
    counts = Counter()
    shifts, benefits = [], []
    for case, at in pairs:
        z0 = case['baseline'][at]
        all_z = [r['scores'][at] for r in case['branches']]
        for y, z in enumerate(all_z):
            old, now = top(z0) == y, top(z) == y
            counts['before'] += old
            counts['correct'] += now
            counts['fixed'] += now and not old
            counts['broken'] += old and not now
            counts['mismatched'] += sum(top(v) == y for j,v in enumerate(all_z) if j != y)
            delta = margin(z, y) - margin(z0, y)
            counts['marginUp'] += delta > 0
            counts['marginChanged'] += delta != 0
            shifts.append(delta)
            benefits.append(prob(z, y) - mean(prob(v, y) for j,v in enumerate(all_z) if j != y))
    n = len(shifts)
    assert n == 4*counts['before'] == counts['correct']+counts['mismatched']
    assert counts['fixed']-counts['broken'] == counts['correct']-counts['before']
    rate, mismatch = counts['correct']/n, counts['mismatched']/(3*n)
    return dict(counts, n=n, rate=rate, mismatchRate=mismatch, meanMarginDelta=mean(shifts),
                meanProbabilityVsMismatch=mean(benefits), passed=rate>=.6 and rate-counts['before']/n>=.1 and rate-mismatch>=.1)


def analyze(root, batch, condition, cue):
    key = f'b{batch}-{condition}-96'
    saved = read(HERE.parent/'episodes_1199'/'results'/key/'train.json')
    shared = saved['finish'][0]
    cases, elapsed = [], []
    questions = [[16+i, 24+j, k] for k in (cue,32) for i in range(4) for j in range(4)]
    for start in (0,8):
        folder = root/f'{key}-{cue}-{start}'
        data = read(folder/'trace.json.gz')
        assert (data['shared'],data['key'],data['cue'],data['start']) == (shared,key,cue,start)
        assert data['questions'] == questions and len(data['samples']) == 8
        cases.extend(data['samples'])
        timing = read(folder/'time.json')
        assert len(timing) == 32 and all(len(t) == 3 and min(t) > 0 for t in timing)
        elapsed.extend(timing)
    init = cases[0]['initial']
    stats, hist, defects = Counter(), Counter(), []
    worst = 0.
    baseline = cases[0]['baseline']
    assert len(baseline) == 32
    initialOld = [top(baseline[16+j]) == j%4 for j in range(16)]
    for i, case in enumerate(cases):
        assert case['index'] == i and case['question'] == questions[i]
        assert case['initial'] == init and case['baseline'] == baseline
        assert case['storage'] == cases[0]['storage']
        rows = case['branches']
        assert [r['receipt'] for r in rows] == list(range(4))
        assert all(r['first'] == rows[0]['first'] and top(r['first']) == top(baseline[i]) for r in rows)
        states = len({r['after']['fast'] for r in rows})
        stats['distinctStates'] += states == 4
        answers = [top(r['scores'][i]) for r in rows]
        hist[str(len(set(answers)))] += 1
        for y, r in enumerate(rows):
            assert len(r['scores']) == 32 and r['after']['down'] == init['down']
            stats['writes'] += r['after']['fast'] != init['fast']
            stats['damaged'] += sum(initialOld[j] and top(r['scores'][16+j]) != j%4 for j in range(16))
            worst = max(worst, case['deviation'], r['deviation'])
            if answers[y] != y:
                defects.append([i,y,answers[y]])
    assert worst <= .0001
    same = quantify((case,i) for i,case in enumerate(cases))
    retention = sum(initialOld) >= 15 and stats['damaged'] <= 1024*.05
    report = dict(shared=shared, storage=cases[0]['storage'], initialOld=sum(initialOld), stats=dict(stats),
                  answerDiversity=dict(hist), maxDeviation=worst, failures=defects, same=same,
                  retention=retention, passed=same['passed'] and retention)
    if cue != 33:
        axis = cue-34
        def pairs(match):
            for c in cases:
                for j,q in enumerate(questions[:16]):
                    if j != c['index'] and (q[axis] == c['question'][axis]) == match:
                        yield c, j
        transfer = quantify(pairs(True))
        repeats = sum(top(r['scores'][j]) == r['receipt'] for c,j in pairs(False) for r in c['branches'])
        assert transfer['n'] == 192 and len(list(pairs(False))) == 192
        # For unequal attributes, a match to the feedback is a prohibited repetition.
        # The unidentified exact answer is never assigned or scored.
        selectivity = transfer['rate'] - repeats/768
        report.update(transfer=transfer, otherRepeats=repeats, otherRate=repeats/768,
                      selectivity=selectivity, passed=report['passed'] and transfer['passed'] and selectivity>=.3)
    return report


def score(root):
    return {f'b{b}-{training}-{cue}': analyze(root,b,training,cue)
            for b in (0,1) for training in ('single','multi') for cue in (33,34,35)}


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path, nargs='?', default=HERE/'results')
    print(json.dumps(score(cli.parse_args().root), indent=2, allow_nan=False))
