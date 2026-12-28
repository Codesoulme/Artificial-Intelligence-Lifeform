"""Verify retrieval and edits with scalar labels, then descend every tree independently."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from train import ROOT,read

SIDES = ('same','fact','op','both')
METHODS = ('direct','cold','warm','repair')
SWAPS = [(a,b) for a in range(24) for b in range(a+1,24) if a//12==b//12]


def replay(data,prior,signs,trace):
    op,lhs,rhs,label = data[:,-4:].T
    x = data[:,:-4]
    test = (x==label[:,None])*1.
    branch = signs[x]*1.
    first = np.zeros((24,24))
    second = first.copy()
    weights = first.copy()
    if prior is not None:
        weights[np.arange(24),prior] = np.log(69.)

    losses = []
    for step in range(81):
        prob = np.exp(weights)
        prob /= prob.sum(1)[:,None]
        right = (prob[op]*branch).sum(1)
        a = (test*prob[lhs]).sum(1)
        b = (test*prob[rhs]).sum(1)
        likelihood = a*(1-right)+b*right+1.e-10
        if step in (0,80):
            losses.append(-np.log(likelihood).mean())
        if step==80:
            break
        deriv = np.zeros_like(prob)
        for ids,feature,factor in ((op,branch,b-a),(lhs,test,1-right),(rhs,test,right)):
            term = -feature*(factor/likelihood)[:,None]
            np.add.at(deriv,ids,term)
        deriv /= len(data)
        grad = prob*(deriv-(deriv*prob).sum(1)[:,None])
        first = .9*first+.1*grad
        second = .999*second+.001*grad**2
        weights -= .18*first/(1-.9**(step+1))/(np.sqrt(second/(1-.999**(step+1)))+1.e-8)
    np.testing.assert_allclose(trace,losses,atol=1.e-7,rtol=1.e-7)
    return weights


def solve(problem,addresses,signs):
    memory,ops,ends = problem
    answer = []
    for states in memory.tolist():
        observed = []
        for k,values in enumerate(states):
            node = 0
            while node<127:
                code = values[addresses[ops[k,node]]]
                node = 2*node+1+int(signs[code])
            observed.append(values[addresses[ends[k,node-127]]])
        answer.append(observed)
    return answer


def source(index,models):
    rng = np.random.default_rng(9141200+index)
    symbols = rng.permutation(24).tolist()
    slots = rng.permutation(24).tolist()
    aligned = sorted(symbols[:12])+sorted(symbols[12:])
    weights = models[f'12/{index}']['models']['learn']['weights']
    result = [weights[s].index(max(weights[s])) for s in aligned]
    assert result==[slots[symbols.index(sym)] for sym in aligned]
    return result


def swapped(layout,pair):
    x,y = pair
    new = layout.copy()
    new[x],new[y] = layout[y],layout[x]
    return new


def generate(index,base):
    rng = np.random.default_rng(9218500+index)
    p,q = rng.permutation(12)[:2],12+rng.permutation(12)[:2]
    layouts = [base,swapped(base,p),swapped(base,q),swapped(swapped(base,p),q)]
    inputs = []
    for _ in range(6):
        left = rng.permutation(12)
        others = np.roll(left,-rng.integers(1,12))
        for j in range(12):
            raw = rng.integers(0,4,24)
            raw[12:] &= 1
            while raw[1]==index%4:
                raw[1] = rng.integers(0,4)
            inputs.append(raw[np.argsort(base)].tolist()+[12+j,int(left[j]),int(others[j])])
    return layouts,inputs


def respond(table,inputs,gates):
    return [row[table[row[-1] if gates[row[table[row[-3]]]] else row[-2]]] for row in inputs]


def check_update(entry,bank,inputs,answers,signs):
    def loss(layout):
        return sum(a!=b for a,b in zip(respond(layout,inputs,signs),answers,strict=True))
    prices = list(map(loss,bank))
    assert prices==entry['costs']
    prior = bank[prices.index(min(prices))]
    choices = entry['selected']
    assert prior==choices['direct']
    current = prior
    log = []
    for _ in range(4):
        costs = [loss(swapped(current,p)) for p in SWAPS]
        best = min(costs)
        ties = [i for i,cost in enumerate(costs) if cost==best]
        log.append([loss(current),best,ties])
        if best>=loss(current):
            break
        current = swapped(current,SWAPS[ties[0]])
    assert log==entry['trace'] and choices['repair']==current
    data = np.column_stack([inputs,answers])
    for name in ('cold','warm'):
        scores = replay(data,prior if name=='warm' else None,signs,entry['losses'][name])
        assert np.all(scores.max(axis=1)-scores[np.arange(24),choices[name]]<1.e-6)


def problem(index,seed,base):
    rng = np.random.default_rng(9220000+seed+index)
    logical = rng.integers(0,4,(32,24))
    logical[:,1] = index%4
    logical[:,12:] &= 1
    states = np.tile(logical,(13,1,1))
    for k in range(12):
        states[1+k,:,12+k] = 1-logical[:,12+k]
    return states[:,:,np.argsort(base)],12+rng.integers(12,size=(32,127)),rng.integers(12,size=(32,128))


def metrics(layout,base,table,out,truth,before,old):
    bad = [k for k in range(24) if layout[k]!=table[k]]
    missed = sum(layout[k]!=base[k] for k in bad)
    z = dict(exact=int(not bad),joint=0,missed=missed,damaged=len(bad)-missed,changes=0,stable=0,moved=0,kept=0)
    for col in range(32):
        z['joint'] += int(all(out[j][col]==truth[j][col] for j in range(13)))
        for row in range(13):
            change = truth[row][col]!=old[row][col]
            right = truth[row][col]==out[row][col] and old[row][col]==before[row][col]
            z['changes' if change else 'stable'] += 1
            z['moved' if change else 'kept'] += int(right)
    return z


def audit(root):
    source_fit = read(ROOT.parent/'softbind_1384/results/fit.json')
    fit = read(root/'fit.json')
    bases = [source(i,source_fit['records']) for i in range(12)]
    assert fit['bank']==sorted(bases) and len(fit['records'])==12
    assert fit['gates']==source_fit['gates'] and fit['gates'][:2]==[0,1]
    signs = np.asarray(fit['gates'])
    outputs = {s:read(root/f'{s}.json.gz') for s in (282000,283000)}
    assert all(raw['seed']==s and len(raw['results'])==12 for s,raw in outputs.items())
    decisions = {}
    groups = {s+'/'+m:Counter() for s in SIDES for m in METHODS}
    for index,record in enumerate(fit['records']):
        base = bases[index]
        layouts,inputs = generate(index,base)
        labels = [respond(layout,inputs,[0,1,0,0]) for layout in layouts]
        assert record['inputs']==inputs and record['answers']==labels
        for k,side in enumerate(SIDES):
            update = record['updates'][side]
            check_update(update,fit['bank'],inputs,labels[k],signs)
            retrieved = int(base==update['selected']['direct'])
            hidden = int(k>0 and labels[0]==labels[k])
            for seed,raw in outputs.items():
                test = problem(index,seed,base)
                truth = solve(test,layouts[k],signs)
                old = solve(test,base,signs)
                results = raw['results'][index]
                measures = {}
                for name in METHODS:
                    table = update['selected'][name]
                    out = solve(test,table,signs)
                    assert out==results[side][name]
                    row = metrics(layouts[k],base,table,out,truth,results['same'][name],old)
                    measures[name] = row
                    groups[side+'/'+name].update(row,retrieved=retrieved,hidden=hidden)
                decisions[f'{seed}/{index}/{side}'] = dict(metrics=measures,hidden=hidden,retrieved=retrieved)
    assert decisions==read(root/'decisions.json.gz')
    for z in groups.values():
        for field in ('exact','missed','damaged','retrieved','hidden'):
            assert z[field]%2==0
            z[field] //= 2
    checks = {}
    for side in SIDES:
        z = groups[side+'/repair']
        if side=='same':
            checks[side] = z['joint']==768 and z['exact']==12
        else:
            checks[side] = z['exact']>=10 and 20*z['joint']>=19*768 and all(
                z[den]>0 and 20*z[num]>=19*z[den] for num,den in [('moved','changes'),('kept','stable')])
    sums = {m:sum(groups[s+'/'+m]['joint'] for s in SIDES[1:]) for m in METHODS}
    checks['advantage'] = sums['repair']>=sums['warm'] and all(sums['repair']>sums[m] for m in ('direct','cold'))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,sums=sums,keep=all(checks.values()))
    print('Verified hidden revisits, local swaps, gradients and paired answers.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
