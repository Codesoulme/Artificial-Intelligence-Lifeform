"""Rebuild the feasible sets, every selected question, read, counterfactual and held-out answer."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from train import ROOT,read
from softassign_1386.audit import source,respond,solve
from onequery_1387.audit import generate as old_generate,menu as old_menu
from opmatch_1388.audit import generate,menu,alternatives
from cycle_1268.stream import layout

METHODS = ('live','direct','single','random')
SIDES = ('same','fact','op','both')
SIGNS = np.array([0,1,0,0])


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


def materials(fit):
    parent = read(ROOT.parent/'opmatch_1388/results/fit.json')
    trained = read(ROOT.parent/'softbind_1384/results/fit.json')
    ranked = []
    for i,r in enumerate(parent['records']):
        for k,key in enumerate(SIDES):
            update = r['updates'][key]
            ranked.append((-update['policies']['expanded']['count'],i,k,update))
    cases = [(0,23,3,parent['diagnostic'])]+sorted(ranked)[:5]+[r for r in ranked if r[0]==0]
    assert len(cases)==len(fit['records'])==8
    for j,(_,i,k,update) in enumerate(cases):
        original = source(i%12,trained['records'])
        tables,examples = (generate if j else old_generate)(i,original)
        questions,_ = (menu if j else old_menu)(i,original)
        target = tables[k]
        labels = respond(target,examples,SIGNS)
        base = update['selected']['balanced']
        edges = []
        for op in range(12,24):
            slots = [slot for slot in sorted(update['selected']['direct'][12:]) if
                     all(row[base[row[-1] if SIGNS[row[slot]] else row[-2]]]==label
                         for row,label in zip(examples,labels,strict=True) if row[-3]==op)]
            edges.append(slots)
        assert edges==update['edges']
        choices = sorted([base[:12]+rest for rest in alternatives(edges)])
        votes = [respond(table,questions,SIGNS) for table in choices]
        assert fit['records'][j]==dict(index=i,side=SIDES[k],tables=choices,votes=votes)
        yield original,target,respond(target,questions,SIGNS),votes,choices,i


def simulate(votes,truth,j,stored=None,random=False):
    order = np.random.default_rng(9618900+j).permutation(256).tolist()
    active = list(range(len(votes)))
    log = []
    pending = None
    for t in range(6):
        if len(active)<=1:
            break
        costs = [sum(v**2 for v in Counter(votes[i][k] for i in active).values()) for k in range(256)]
        if min(costs)==len(active)**2:
            break
        q = order[t] if random else costs.index(min(costs))
        if stored is not None and len(stored)==t:
            pending = q
            break
        reply = truth[q] if stored is None else stored[t]
        active = [i for i in active if votes[i][q]==reply]
        log.append([q,reply,len(active)])
    return dict(log=log,choice=active[0] if len(active)==1 else None,count=len(active),question=pending)


def problem(original,index,j,seed):
    rng = np.random.default_rng(9620000+seed+j)
    values = rng.integers(0,4,(32,24))
    values[:,1] = index%4
    values[:,12:] &= 1
    states = np.tile(values,(13,1,1))
    for n in range(12):
        states[n+1,:,n+12] ^= 1
    return states[:,:,np.argsort(original)],12+rng.integers(12,size=(32,127)),rng.integers(12,size=(32,128))


def inspect_case(data,j,case):
    original,target,truth,votes,choices,index = case
    desired = []
    before = None
    faults = 0
    for t,step in enumerate(data['steps']):
        path = simulate(votes,truth,j,decode(data['steps'][t-1],j)[:t] if t else [])
        q = path['question']
        value = (t+j)%4 if q is None else truth[q]
        desired.append(value)
        faults += verify_step(step,j,t,value,desired,before)
        before = step['after'][j]
    actual = decode(data['steps'][-1],j)
    routes = dict(live=simulate(votes,truth,j,actual),single=simulate(votes,truth,j,actual[:1]),
                  direct=simulate(votes,truth,j),random=simulate(votes,truth,j,random=True))
    result = data['results'][j]
    assert result['routes']==routes
    branch = data['branch']
    first = simulate(votes,truth,j,[])['question']
    new = (actual[0]+1)%4 if first is None else min(set(row[first] for row in votes)-{actual[0]})
    faults += verify_step(branch,j,0,new,[new]+desired[1:],before)
    revised = simulate(votes,truth,j,decode(branch,j))
    assert branch['routes'][j]==revised
    selected = routes['live']['choice']
    changed = int(selected is not None and selected!=revised['choice'])
    test = problem(original,index,j,data['seed'])
    correct = solve(test,target,SIGNS)
    scores = {}
    for name,path in routes.items():
        pick = path['choice']
        output = None if pick is None else solve(test,choices[pick],SIGNS)
        assert output==result['outputs'][name]
        passed = pick is not None and choices[pick]==target
        joint = 0 if output is None else sum(all(output[h][k]==correct[h][k] for h in range(13)) for k in range(32))
        scores[name] = dict(exact=int(passed),wrong=int(not passed and pick is not None),
                            joint=joint,abstain=int(pick is None),asked=len(path['log']))
    return dict(metrics=scores,changed=changed,faults=faults,match=int(routes['live']==routes['direct']))


def audit(root):
    cases = list(materials(read(root/'fit.json')))
    rows,groups,checks = {},{},{}
    for turn,seed in enumerate((282000,283000)):
        data = read(root/f'{seed}.json.gz')
        assert data['seed']==seed and data['items']==layout(turn)[::1-2*turn]
        assert len(data['steps'])==6 and len(data['results'])==8
        group = {m:Counter() for m in METHODS}
        group.update(changed=0,match=0,faults=0)
        for j,case in enumerate(cases):
            row = inspect_case(data,j,case)
            rows[f'{seed}/{j}'] = row
            for name in METHODS:
                group[name].update(row['metrics'][name])
            for field in ('changed','match','faults'):
                group[field] += row[field]
        groups[str(seed)] = group
        z = group['live']
        checks[str(seed)] = dict(memory=group['changed']==6 and group['match']==8 and not group['faults'],
                                 correct=z['joint']==192 and z['exact']==6 and not z['wrong'] and z['abstain']==2,
                                 gain=all(group[m]['exact']<z['exact'] for m in ('single','random')))
    assert read(root/'decisions.json.gz')==rows
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(r.values()) for r in checks.values()))
    print('Verified all feedback writes, decisions, interventions and new query trees.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
