"""Reconstruct supervision, verify gradients and learning traces, independently descend every test tree."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from train import ROOT, read, world

METHODS = ('learn','short','blind','reverse','shuffle')


def reconstruct(n,index):
    random = np.random.default_rng(9140000+100*n+index)
    names = random.permutation(2*n)
    places = random.permutation(2*n)
    lookup = np.empty(2*n,int)
    lookup[names] = places
    samples = []
    for _ in range(32):
        order = random.permutation(n)
        other = np.roll(order,-int(random.integers(1,n)))
        for j,(a,b) in enumerate(zip(order,other,strict=True)):
            while True:
                bits = random.integers(0,4,2*n)
                if bits[a]!=bits[b] and bits[1]!=index%4:
                    break
            bits[n:] &= 1
            state = bits[np.argsort(places)]
            left,right = names[a],names[b]
            token = names[n+j]
            picked = [left,right][state[lookup[token]]]
            samples.append([*state,token,left,right,state[lookup[picked]]])
    rows = np.array(samples)
    assert all(np.array_equal(x,y) for x,y in zip((names,places,rows),world(n,index),strict=True))
    return names,places,lookup,rows


def replay(n,index,mode,answers,signs,model):
    data = answers[:12*n] if mode=='short' else answers
    op,lhs,rhs,label = data[:,-4:].T
    if mode=='shuffle':
        rng = np.random.default_rng(9150000+100*n+index)
        label = label[rng.permutation(len(data))]
    x = data[:,:-4]
    test = (x==label[:,None])*1.
    branch = signs[x]*1.
    if mode=='reverse':
        branch = 1-branch
    if mode=='blind':
        branch.fill(.5)
    first = np.zeros((2*n,2*n))
    second = first.copy()
    weights = first.copy()
    losses = []
    for step in range(81):
        prob = np.exp(weights)
        prob /= prob.sum(1)[:,None]
        right = (prob[op]*branch).sum(1)
        a = (test*prob[lhs]).sum(1)
        b = (test*prob[rhs]).sum(1)
        likelihood = a*(1-right)+b*right+1.e-10
        if step in (0,10,40,80):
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
    np.testing.assert_allclose(model['loss'],losses,rtol=1.e-7,atol=1.e-7)
    np.testing.assert_allclose(model['weights'],weights,rtol=1.e-6,atol=1.e-6)


def inputs(n,index,seed,names,places):
    rng = np.random.default_rng(9160000+seed+100*n+index)
    state = rng.integers(0,4,(32,2*n))
    state[:,n:] &= 1
    state[:,1] = index%4
    variants = np.tile(state,(1+n,1,1))
    for i in range(n):
        variants[i+1,:,n+i] = 1-state[:,n+i]
    operators = names[rng.integers(n,(2*n),size=(32,127))]
    leaves = names[rng.integers(n,size=(32,128))]
    return variants[:,:,np.argsort(places)],operators,leaves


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


def measure(result,truth,actual,expected,names,n):
    fail = actual!=expected
    row = dict(facts=int(fail[names[:n]].sum()),ops=int(fail[names[n:]].sum()),
               exact=int(not fail.any()),joint=0,changes=0,moved=0,stable=0,kept=0)
    for k in range(32):
        row['joint'] += int(all(x[k]==y[k] for x,y in zip(result,truth,strict=True)))
        initial = result[0][k]==truth[0][k]
        for j in range(1,n+1):
            change = truth[j][k]!=truth[0][k]
            row['changes' if change else 'stable'] += 1
            row['moved' if change else 'kept'] += int(initial and result[j][k]==truth[j][k])
    return row


def audit(root):
    fit = read(root/'fit.json')
    archive = read(ROOT.parent/'revisit_1383/results/fit.json')
    signs = np.array([int(x>0) for x in archive['theta'][36:]])
    assert signs.tolist()==fit['gates'] and signs[:2].tolist()==[0,1]
    raw = {s:read(root/f'{s}.json.gz') for s in (282000,283000)}
    assert all(log['seed']==s and len(log['outputs'])==36 for s,log in raw.items())
    assert len(fit['records'])==36
    checks,groups,decisions = {},{},{}
    for n in (3,6,12):
        totals = {m:Counter() for m in METHODS}
        for index in range(12):
            key = f'{n}/{index}'
            record = fit['records'][key]
            diff = record['difference']
            assert (index and not diff) or (not index and len(diff)==2 and max(diff)<1.e-7)
            names,places,gold,training = reconstruct(n,index)
            for name in METHODS:
                replay(n,index,name,training,signs,record['models'][name])
            for seed,log in raw.items():
                problem = inputs(n,index,seed,names,places)
                truth = solve(problem,gold,signs)
                metrics = {}
                for name in METHODS:
                    scores = record['models'][name]['weights']
                    selected = np.array([row.index(max(row)) for row in scores])
                    result = solve(problem,selected,1-signs if name=='reverse' else signs)
                    assert result==log['outputs'][key][name]
                    row = measure(result,truth,selected,gold,names,n)
                    metrics[name] = row
                    totals[name].update(row)
                decisions[f'{seed}/{key}'] = metrics
        for name,z in totals.items():
            for field in ('exact','facts','ops'):
                assert z[field]%2==0
                z[field] //= 2
            groups[f'{n}/{name}'] = dict(z)
        primary = totals['learn']
        checks[str(n)] = dict(address=primary['exact']>=10,joint=20*primary['joint']>=19*768,
                              beats=all(primary['joint']>totals[m]['joint'] for m in ('reverse','blind','shuffle')),
                              moved=primary['changes']>=64 and primary['moved']*20>=primary['changes']*19,
                              kept=primary['kept']*20>=primary['stable']*19)
    assert decisions==read(root/'decisions.json.gz')
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(d.values()) for d in checks.values()))
    print('Checked supervision, optimizer, addresses and every intervention.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
