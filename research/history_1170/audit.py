"""Reconstruct each arrival and answer without importing the candidate implementation."""
import gzip
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'speed_1169'))
import experiment as environment
import numpy as np
from person import Person, Backbone, digest, public_seed

BRANCHES = ('keep', 'split', 'unanimous', 'both', 'return')
METHODS = ('counter', 'latest', 'bayes', 'frequency', 'masked', 'rnn')


def scalar(p, c, bits):
    initial, recurrent, inp, bias, output, intercept = p
    h = list(map(math.tanh, initial[c]))
    for bit in bits:
        h = [math.tanh(sum(h[i]*recurrent[i][j] for i in range(6)) + inp[j]*(2*bit-1)+bias[j])
             for j in range(6)]
    return 1/(1+math.exp(-sum(x*y for x,y in zip(h, output))-intercept[0]))


def code(bits):
    return int('1'+''.join(map(str, bits[-4:])), 2)


def ballot(votes):
    return int(len(set(votes)) > 1), sorted(votes)[1]


def queries(w, mode):
    result = []
    for t, row in enumerate(w['votes']):
        start = w['order'][t]
        candidates = [(start+j)%4 for j in range(4)]
        preferred = [a for a in candidates if ballot(row[a])[0] == t%2]
        result.append(preferred[0] if mode == 'alternate' and preferred else start)
    return result


def check_fit(fit):
    count = np.zeros((2, 32), int)
    yes = np.zeros_like(count)
    kinds, labels = [], []
    for i, w in enumerate(environment.worlds(range(217100,217612))):
        y = w['truth'][BRANCHES[i%4]]
        history = [[], []]
        k, a = [], []
        for t, j in enumerate(queries(w, 'alternate')):
            if t >= 3:
                history[k[t-3]].append(a[t-3])
            c, m = ballot(w['votes'][t][j])
            hit = int(m == y[t][j])
            h = code(history[c])
            count[c,h] += 1
            yes[c,h] += hit
            k.append(c)
            a.append(hit)
        kinds.append(k)
        labels.append(a)
    assert fit['data'] == digest([kinds, labels])
    assert fit['count'] == count.tolist() and fit['yes'] == yes.tolist()
    assert fit['bayes'] == fit['grid'][fit['losses'].index(min(fit['losses']))]
    assert fit['parameters'] == 67 and fit['grad_max'] < 1e-7
    lookup = {}
    loss = 0.
    for c in (0,1):
        for h in range(1,32):
            bits = list(map(int, bin(h)[3:]))
            p = scalar(fit['weights'], c, bits)
            lookup[c,h] = p
            loss -= yes[c,h]*math.log(p) + (count[c,h]-yes[c,h])*math.log1p(-p)
    assert abs(loss/count.sum()-fit['loss'][1]) < 1e-10
    return lookup


def replay(w, mode, b, q, answers, codes, traces, fit, lookup):
    assert queries(w, mode) == q and len(q) == len(codes) == 24 and len(answers) == 21
    assert set(traces) == set(METHODS)
    assert all(len(v) == 24 for pair in traces.values() for v in pair)
    y = w['truth'][b]
    hist, last, levels, prob = [[], []], [None,None], [2,2], [.5,.5]
    hazard, error = fit['bayes']
    scores = {m:[0]*10 for m in METHODS}
    prior = {m:w['initial'] for m in METHODS}
    previous = w['initial']
    follow = {}
    seen = False
    gains = [0,0]
    for t, row in enumerate(w['votes']):
        first = False
        if t >= 3:
            j = t-3
            addr = q[j]
            cat, maj = ballot(w['votes'][j][addr])
            hit = int(maj == y[j][addr])
            assert hit == answers[j]
            hist[cat].append(hit)
            levels[cat] = min(3,max(0,levels[cat]+2*hit-1))
            p = prob[cat]
            for _ in range(0 if last[cat] is None else j-last[cat]):
                p = p*(1-hazard) + (1-p)*hazard
            likelihood = 1-error if hit else error
            prob[cat] = p*likelihood/(p*likelihood+(1-p)*(1-likelihood))
            last[cat] = j
            first = not seen and y[j][addr] != w['truth']['keep'][j][addr]
            seen |= first
        both = [code(z) for z in hist]
        assert codes[t] == both
        states = dict(counter=levels, latest=[(z or [1])[-1] for z in hist], bayes=prob,
                      frequency=[(fit['yes'][c][h]+1)/(fit['count'][c][h]+2) for c,h in enumerate(both)],
                      masked=[lookup[c,code(z[-1:])] for c,z in enumerate(hist)],
                      rnn=[lookup[c,h] for c,h in enumerate(both)])
        for m, state in states.items():
            stored, pred = traces[m]
            assert all(abs(x-z)<1e-10 for x,z in zip(state,stored[t],strict=True))
            now = [v >= (2 if m=='counter' else .5) for v in state]
            a = scores[m]
            changed = None
            if first:
                a[6] = int(follow[m][cat] != hit)
                a[7] = int(a[6] and now[cat] == hit)
                if a[7]:
                    changed = cat
            follow[m] = now
            assert len(pred[t]) == 4
            for i,v in enumerate(row):
                c, majority = ballot(v)
                assert pred[t][i] == (majority if now[c] else 1-majority)
                if pred[t][i] != y[t][i]:
                    a[1] += 1
                    a[2] += int(prior[m][i] == previous[i] == y[t][i])
                    if w['cut']+3 <= t < w['cut']+10:
                        a[0] += 1
                        a[4+int(seen)] += 1
                    a[3] += int(w['cut'] <= t < w['cut']+3)
                    a[8] += int(changed == c)
                    a[9] += int(t==23)
            prior[m] = pred[t]
        for z,x,truth in zip(prior['rnn'],prior['masked'],y[t],strict=True):
            if z != x:
                gains[int(z != truth)] += 1
        previous = y[t]
    return scores, gains


def core_check(demo, w, ref, lookup):
    q, answers, codes, preds = ref
    seed, keys, trace = demo['seed'], demo['keys'], demo['trace']
    assert seed == w['seed'] and len(trace) == 25 and len(set(keys)) == 10
    backbone = Backbone(public_seed(seed))
    mismatches = errors = 0
    for i, entry in enumerate(trace):
        person = Person.restore(entry['state'],entry['sha'],'core',seed,backbone)
        rows = person.directions(keys).tolist()
        assert rows[6:] == [2,3,2,3]
        current = [int(''.join(map(str,rows[j:j+3])),4) for j in (0,3)]
        if i == 0:
            assert current == [1,1]
        else:
            assert current == entry['codes']
            errors += sum(x!=y for x,y in zip(current,codes[i-1]))
            prediction = []
            for v in w['votes'][i-1]:
                c,m = ballot(v)
                prediction.append(m if lookup[c,current[c]] >= .5 else 1-m)
            assert prediction == entry['pred']
            mismatches += sum(x!=y for x,y in zip(prediction,preds[i-1]))
            touched = set(np.flatnonzero((person.places != prev).any(1)))
            allowed = set()
            if i >= 4:
                j = i-4
                c,_ = ballot(w['votes'][j][q[j]])
                allowed.update(keys[3*c:3*c+3])
            assert touched <= allowed
        prev = person.places
    assert (mismatches, errors) == (demo['mismatch'], demo['code_errors'])
    # Start over in this process at the checkpoint after twelve decisions.
    mid = trace[12]
    person = Person.restore(mid['state'], mid['sha'], 'core', seed, backbone)
    for t in range(12,24):
        j = t-3
        c,_ = ballot(w['votes'][j][q[j]])
        target = keys[3*c:3*c+3]
        h = int(''.join(map(str,person.directions(target).tolist())),4)
        new = code([int(b) for b in bin(h)[3:]]+[answers[j]])
        if new != h:
            person.lesson(target,[int(v) for v in np.base_repr(new,4).zfill(3)])
        assert digest(person.state()) == trace[t+1]['sha']


def audit(dest):
    r = json.loads((dest/'report.json').read_bytes())
    lookup = check_fit(r['fit'])
    a = r['intervention']
    changes = 0
    for h in range(16,32):
        for c in (0,1):
            x,z = lookup[c,h],lookup[c,h^14]
            assert abs(x-a['original'][h-16][c]) < 1e-10 and abs(z-a['flipped'][h-16][c]) < 1e-10
            changes += int((x>=.5) != (z>=.5))
    assert a['changes'] == changes
    seeds = r['seeds']
    assert seeds in ([217999], list(range(218000,218128)))
    ws, totals, gains = {}, {}, {}
    waiting = {(mode+'/'+b,s) for mode in ('alternate','random') for b in BRANCHES for s in seeds}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        for s in seeds:
            w = json.loads(next(f))
            assert w['seed']==s and 9 <= w['cut'] <= 14
            ws[s] = w
            for t,row in enumerate(w['votes']):
                for i,v in enumerate(row):
                    for b in BRANCHES:
                        flip = t>=w['cut'] and (b=='both' or (b=='return' and t<w['cut']+5)
                              or (b=='split' and len(set(v))>1) or (b=='unanimous' and len(set(v))==1))
                        assert w['truth'][b][t][i] == w['truth']['keep'][t][i]^int(flip)
        for line in f:
            prefix,s,q,answers,codes,traces = json.loads(line)
            waiting.remove((prefix,s))
            scores,pair = replay(ws[s],*prefix.split('/'),q,answers,codes,traces,r['fit'],lookup)
            gains[prefix] = [x+y for x,y in zip(gains.get(prefix,[0,0]),pair)]
            for m,vec in scores.items():
                key = prefix+'/'+m
                assert vec == r['scores'][key][seeds.index(s)], (key,s,vec)
                totals[key] = [x+y for x,y in zip(totals.get(key,[0]*10),vec,strict=True)]
            if s==seeds[0] and prefix=='alternate/both':
                ref = q,answers,codes,traces['rnn'][1]
    assert not waiting and totals==r['totals'] and gains==r['changes']
    core_check(json.loads((dest/'core.json').read_bytes()),ws[seeds[0]],ref,lookup)
    assert r['passed'] == (all(r['gates'].values()) if len(seeds)>1 else None)
    print('audited',len(seeds)*60,'trajectories, 25 snapshots, 12 resumed steps')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
