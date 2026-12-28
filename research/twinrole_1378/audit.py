"""Reconstruct true roles from the simulated reliable senders and audit the interventions."""
from itertools import permutations, product
from pathlib import Path
import sys
import numpy as np

from train import ROOT, read

TOKENS = ['青岚','素川','晴湾']
METHODS = ('active','table','pooled','current','first','second')


def replay(pair, histories):
    gen = np.random.default_rng(8561780 + pair)
    facts = gen.permutation(4)[:3].tolist()
    edited = facts.copy()
    edge = pair % 3
    edited[(edge+1)%3] = edited[edge]
    permutation = gen.permutation(3)
    reports = []
    normal = [None]*3
    altered = [None]*3
    for i, loc in enumerate(permutation):
        liar = gen.integers(3)
        left = int(gen.integers(2))
        normal[loc] = left
        altered[loc] = left ^ int(i == edge)
        for who in range(3):
            phrase = ['（不同、相同）','（相同、不同）'][left ^ int(who == liar)]
            for _ in range(1+2*int(who == liar)):
                reports.append([i, (i+1)%3, who, TOKENS[loc]+phrase])
    gen.shuffle(reports)
    for scene, expected in zip(histories, [facts,edited], strict=True):
        assert scene == dict(checked=expected, reports=reports, later=[facts[1],facts[2],facts[0]])
    assert sum(a!=b for a,b in zip(normal,altered)) == 1
    return normal, altered


def queries():
    simple, deep = [], []
    for a,b,c in permutations('甲乙丙'):
        simple.extend([[op,a,b] for op in TOKENS])
        for root in TOKENS:
            for child in TOKENS:
                deep.append([root,[child,a,b],c])
                deep.append([root,a,[child,b,c]])
    return dict(single=simple,nested=deep)


def solve(memory, tasks):
    def resolve(node):
        while isinstance(node,list):
            index = memory[3+TOKENS.index(node[0])]
            if index > 1:
                return -1
            node = node[1+index]
        return memory['甲乙丙'.index(node)]
    return [resolve(q) for q in tasks]


def compare(a,b,x,y):
    same = np.equal(a,b)
    ok = np.equal(a,x) & np.equal(b,y)
    return dict(affected=int(sum(~same)),correct=int(sum(~same & ok)),
                stable=int(sum(same)),intact=int(sum(same & ok)))


def decode(step,j):
    return [max(range(4), key=lambda i: sum(head[i] for head in row))
            for row in step['reads'][j]['score'][:6]]


def verify_step(step, j, slot, value, desired, before):
    assert step['slot'] == slot and step['values'][j] == value
    if before is not None:
        assert before == step['before'][j]
    n = len(desired)
    actual = decode(step,j)[:n]
    r = step['reads'][j]
    errors = sum(a!=b for a,b in zip(actual,desired,strict=True))
    errors += int(r['reverse'][:n]!=actual or r['scoreGap']>1e-6 or r['coverGap']>1e-6)
    errors += sum(sum(z) <= len(z)*.99 for z in r['coverage'][:n])
    for site in ['m2.','m4.']:
        info = step['stats'][j][site]
        errors += int(info['rank']!=n or info['current']>1e-6 or info['spill']>1e-6)
    return errors


def verify_answers(memory,record,tasks):
    output = solve(memory,tasks)
    assert record == dict(single=output[:18],nested=output[18:])
    return output


def inspect_case(data, j, scene, truth, common, tasks):
    steps = data['steps']
    assert len(steps)==9 and len(data['branches'])==3
    known = decode(steps[2],j)
    inferred = common.copy()
    for mark in range(3):
        a,b = next((a,b) for a,b,_,s in scene['reports'] if s.startswith(TOKENS[mark]))
        inferred[mark] ^= int(known[a]==known[b])
    before = None
    faults = reads = 0
    desired = []
    for i, step in enumerate(steps):
        slot = i%6
        if i<6:
            value = (scene['checked']+inferred)[slot]
            desired.append((scene['checked']+truth)[slot])
        else:
            value = scene['later'][slot]
            desired[slot] = value
        faults += verify_step(step,j,slot,value,desired,before)
        reads += len(desired)
        before = step['after'][j]
    memory = decode(steps[-1],j)
    later = scene['later']
    vectors = dict(active=memory, table=desired, pooled=later+[1-v for v in truth],
                   current=later+common, first=later+[0,0,0], second=later+[1,1,1])
    outputs = {key: solve(row,tasks) for key,row in vectors.items()}
    actual = verify_answers(memory,data['answers'][j],tasks)
    reference = outputs['table']
    metrics = {}
    for method in METHODS:
        ok = np.equal(outputs[method],reference)
        metrics[method] = dict(single=int(ok[:18].sum()),nested=int(ok[18:].sum()),
                               roles=int(np.equal(vectors[method][3:],truth).sum()))
    flips = []
    for slot, step in enumerate(data['branches'],3):
        ideal = desired.copy()
        ideal[slot] = 1-ideal[slot]
        faults += verify_step(step,j,slot,int(memory[slot]==0),ideal,before)
        reads += 6
        post = verify_answers(decode(step,j),step['answers'][j],tasks)
        flips.append(compare(reference,solve(ideal,tasks),actual,post))
    return dict(memory=memory,reference=truth,metrics=metrics,flips=flips,reads=reads,faults=faults),outputs


def totals(rows):
    return {key:sum(x[key] for x in rows) for key in rows[0]}


def passed(observations):
    return all(0 < z['affected'] == z['correct'] and 0 < z['stable'] == z['intact'] for z in observations)


def audit(root):
    fit = read(root/'fit.json')
    assert fit['questions']==queries() and len(fit['histories'])==8
    tasks = fit['questions']['single'] + fit['questions']['nested']
    proofs = read(root/'decisions.json.gz')
    groups, checks = {}, {}
    slots = [[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35]],
             [[19,24,34],[19,24,35],[16,24,34],[18,24,34],[17,24,34],[19,26,35],[19,25,35],[19,27,35]]]
    for turn,key in enumerate(('282000','283000')):
        data = read(root/(key+'.json.gz'))
        assert data['items']==slots[turn][::1-2*turn] and data['seed']==int(key)
        cases, pairs = [], []
        for pair in range(4):
            scenes = fit['histories'][2*pair:2*pair+2]
            roles = replay(pair,scenes)
            answers = []
            for half, scene in enumerate(scenes):
                case, result = inspect_case(data,2*pair+half,scene,roles[half],roles[0],tasks)
                cases.append(case)
                answers.append(result)
            a,b = answers
            pairs.append({m:compare(a['table'],b['table'],a[m],b[m]) for m in METHODS})
        assert proofs[key]==dict(cases=cases,pairs=pairs)
        flips = [f for item in cases for f in item['flips']]
        metrics = {m:totals([r['metrics'][m] for r in cases]) for m in METHODS}
        twins = {m:totals([p[m] for p in pairs]) for m in METHODS}
        errors = sum(r['faults'] for r in cases)
        count = sum(r['reads'] for r in cases)
        groups[key] = dict(metrics=metrics,pairs=twins,flips=totals(flips),faults=errors,reads=count)
        checks[key+'/read'] = count==8*(21+36) and not errors
        checks[key+'/roles'] = metrics['active']==metrics['table']
        checks[key+'/twins'] = passed([p['active'] for p in pairs])
        checks[key+'/branch'] = passed(flips)
        checks[key+'/gain'] = metrics['active']['nested']>max(metrics[m]['nested'] for m in METHODS[2:])
    assert set(groups)==set(proofs)
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified twin histories, independent simulated roles, all state reads and interventions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
