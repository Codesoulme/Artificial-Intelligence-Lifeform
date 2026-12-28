"""Audit shallow gradients and evaluate each chain using its last divergent decision."""
from pathlib import Path
import sys

import numpy as np
from train import ROOT, read, lesson, learn_one, batch
from chainread_1379.audit import objective, read_memory

ORDER = [5, 0, 3, 2, 1, 4]
SEEDS = [str(k) for k in range(81791,81803)]
SCHEDULES = ['double','alternate','reverse','course']


def one_loss(weights, rows):
    loc = np.exp(weights[:36].reshape(6,6))
    loc /= loc.sum(1,keepdims=True)
    values = np.eye(4)[np.array([r[0] for r in rows])]
    sample = np.arange(len(rows))
    start, symbol, other, side, target = np.array([r[1:] for r in rows]).T
    channels = np.einsum('ij,njk->nik',loc,values)
    logit = channels[sample,symbol]@weights[36:]
    right = 1/(1+np.exp(-logit))
    left_leaf = np.where(side == 0,start,other)
    right_leaf = np.where(side == 0,other,start)
    prob = ((1-right)*channels[sample,left_leaf,target]+right*channels[sample,right_leaf,target])
    return -float(np.log(prob).mean())


def verify_models(fit):
    rows = fit['rows']
    assert rows == read(ROOT.parent/'chainread_1379/results/fit.json')['rows'][:192]
    parts = []
    for row in rows:
        memory, start, op, other, side = row[:5]
        truth = memory[ORDER[start if memory[ORDER[op]]==side else other]]
        parts.append(row[:5]+[truth])
    theta = np.random.default_rng(81791).normal(0,.06,40)
    loss, gradient = learn_one(theta,batch(parts))
    assert abs(loss-one_loss(theta,parts))<1e-10
    for coordinate, delta in enumerate(1e-5*np.eye(40)):
        estimate = (one_loss(theta+delta,parts)-one_loss(theta-delta,parts))/2e-5
        assert abs(gradient[coordinate]-estimate)<1e-7
    patterns = dict(double='2'*120, alternate='12'*60, reverse='2'*60+'1'*60, course='1'*60+'2'*60)
    assert set(fit['models'])==set(patterns)
    for name, pattern in patterns.items():
        assert ''.join('1' if lesson(name,i) else '2' for i in range(1,121))==pattern
        group = fit['models'][name]
        assert sorted(group)==SEEDS
        for key,record in group.items():
            initial = np.random.default_rng(int(key)).normal(0,.06,40)
            first = one_loss(initial,parts) if pattern[0]=='1' else objective(initial,rows)
            assert abs(first-record['curve'][0][1])<1e-10
            weights = np.array(record['theta'])
            expected = [one_loss(weights,parts),objective(weights,rows)]
            assert np.max(np.abs(np.array(record['losses'])-expected))<1e-9


def setup(memory, depth):
    random = np.random.default_rng(8561800+depth)
    position = random.integers(0,depth,size=48)
    choice = random.integers(0,2,size=(depth,48))
    first = np.tile([0,0,1,1,2,2],8)
    second = np.tile([1,2,0,2,0,1],8)
    alternatives = np.where(choice==1,second,3-first-second)
    person = np.arange(48)//6
    marked = np.arange(48)%3
    slots = np.broadcast_to((marked+1)%3,(depth,48)).copy()
    slots[position,np.arange(48)] = marked
    target = memory[0,person,3+slots].copy()
    target[position,np.arange(48)] ^= np.tile([0,0,0,1,1,1],8)
    return person,first,alternatives,slots,target


def solve(memory, design, mapping, signs):
    person,first,alternative,slots,target = design
    facts = memory[:,:,np.asarray(mapping)[[1,4,3]]]
    direction = signs[memory[:,:,np.asarray(mapping)[[2,5,0]]]]
    conflict = direction[:,person,slots]!=target
    levels = np.arange(len(slots))[:,None]+1
    last = np.where(conflict,levels,0).max(axis=1)
    address = np.vstack([first,alternative])[last,np.arange(48)]
    return facts[np.arange(4)[:,None],person,address]


def verify_seed(seed,fit,root,decisions):
    raw = read(root/(seed+'.json.gz'))
    memory = read_memory(seed)
    assert raw['seed']==int(seed) and raw['memory']==memory.tolist()
    for depth in (1,2,4,16,64,256,1024):
        design = setup(memory, depth)
        expected = solve(memory, design, ORDER, np.array([0,1,0,0]))
        moved = expected[1:]!=expected[0]
        assert np.all(moved[np.arange(48)%3,np.arange(48)])
        assert not moved[(np.arange(48)+2)%3,np.arange(48)].any()
        scores = {}
        for method,group in fit['models'].items():
            scores[method] = {}
            for key,model in group.items():
                weights = np.array(model['theta'])
                loc = weights[:36].reshape(6,6).argmax(1)
                result = solve(memory,design,loc,weights[36:]>0)
                assert result.tolist()==raw['outputs'][str(depth)][method][key]
                failures = expected!=result
                bad = failures[:1]|failures[1:]
                scores[method][key] = dict(joint=int(48-failures.any(0).sum()),
                                          moved=int((moved&~bad).sum()),held=int((~moved&~bad).sum()))
        assert decisions[seed+'/'+str(depth)]==dict(scores=scores,changed=int(moved.sum()),answers=expected.tolist())


def audit(root):
    fit = read(root/'fit.json')
    verify_models(fit)
    decisions = read(root/'decisions.json.gz')
    assert len(decisions)==14
    for seed in ('282000','283000'):
        verify_seed(seed,fit,root,decisions)
    groups = {}
    for method in SCHEDULES:
        mapped,passed,totals = [],[],{}
        for key in SEEDS:
            weights = np.array(fit['models'][method][key]['theta'])
            if weights[36]<0 and weights[37]>0 and np.all(weights[:36].reshape(6,6).argmax(1)==ORDER):
                mapped.append(key)
            values = [r['scores'][method][key]['joint'] for r in decisions.values()]
            if min(values)==48:
                passed.append(key)
            totals[key] = sum(values)
        groups[method] = dict(mapped=mapped,passed=passed,totals=totals)
    primary = groups['course']
    checks = dict(coverage=all(48<=r['changed']<=96 for r in decisions.values()),
                  complete=primary['passed']==SEEDS,located=primary['mapped']==SEEDS,
                  advantage=len(primary['passed'])>max(len(groups[m]['passed']) for m in SCHEDULES[:3]))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified curriculum schedules, shallow gradients, last divergent decisions and paired coverage.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
