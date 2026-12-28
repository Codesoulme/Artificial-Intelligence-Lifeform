"""Verify retrieval and edits with scalar labels, then descend every tree independently."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from train import ROOT,read

SIDES = ('same','fact','op','both')
METHODS = ('direct','typed','balanced','warm','repair')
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
    rng = np.random.default_rng(9318600+index)
    permutations = [rng.permutation(12)[:3],rng.permutation(12)[:3]+12]
    layouts = []
    for case in range(4):
        changed = base.copy()
        for bit,indices in enumerate(permutations):
            if case & (1<<bit):
                a,b,c = indices
                changed[a],changed[b],changed[c] = base[b],base[c],base[a]
        layouts.append(changed)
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


def normalize(scores,allowed,rounds):
    matrix = np.where(allowed,np.exp(scores),0.)
    cache = []
    for axis in [1]+[0,1]*rounds:
        norm = matrix.sum(axis,keepdims=True)
        matrix = matrix/norm
        cache.append((norm,matrix,axis))
    return matrix,cache


def deriv(scores,allowed,rounds,data,signs):
    prob,steps = normalize(scores,allowed,rounds)
    ops,first,second,targets = data[:,-4:].T
    eq = (data[:,:24]==targets[:,None]).astype(float)
    dirs = signs[data[:,:24]].astype(float)
    a,b = [(prob[ids]*eq).sum(1) for ids in (first,second)]
    side = (prob[ops]*dirs).sum(1)
    q = (1-side)*a+side*b+1.e-10
    grad = np.zeros_like(prob)
    for ids,values,coef in ((first,eq,1-side),(second,eq,side),(ops,dirs,b-a)):
        np.add.at(grad,ids,values*(-coef/q)[:,None])
    for norm,output,axis in reversed(steps):
        grad = grad/norm
        grad -= (grad*output).sum(axis,keepdims=True)
    return -np.log(q).mean(),grad*np.exp(scores)*allowed/len(q),prob


def verify_masked(prior,data,signs,entry,mode):
    allowed = np.array([[prior.index(k)//12==r//12 for k in range(24)] for r in range(24)])
    scores = np.eye(24)[prior]*np.log(33.)
    rounds = 6 if mode=='balanced' else 0
    if rounds and 'partials' in entry:
        anchor = scores+.1*np.sin(np.arange(576)).reshape(24,24)
        analytic = deriv(anchor,allowed,rounds,data,signs)[1]
        errors = []
        rows,cols = np.where(allowed)
        for pos in np.linspace(0,287,8,dtype=int):
            cell = rows[pos],cols[pos]
            diff = np.zeros_like(anchor)
            diff[cell] = 1.e-5
            estimate = sum(j*deriv(anchor+j*diff,allowed,rounds,data,signs)[0] for j in (1,-1))/2.e-5
            errors.append(abs(analytic[cell]-estimate))
        assert max(errors)<1.e-7 and max(entry['partials'])<1.e-7 and len(entry['partials'])==8
    first,second = np.zeros_like(scores),np.zeros_like(scores)
    for step in range(1,81):
        value,grad,_ = deriv(scores,allowed,rounds,data,signs)
        if step==1:
            before = value
        first = .9*first+.1*grad
        second = .999*second+.001*grad**2
        scores -= .18*first/(1-.9**step)/(np.sqrt(second/(1-.999**step))+1.e-8)
    after,_,prob = deriv(scores,allowed,rounds,data,signs)
    np.testing.assert_allclose(entry['losses'][mode],[before,after],rtol=1.e-6,atol=1.e-6)
    assert abs(entry['residual'][mode]-abs(prob.sum(0)-1).max())<1.e-5
    assert np.all(prob.max(1)-prob[np.arange(24),entry['selected'][mode]]<1.e-5)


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
    scores = replay(data,prior,signs,entry['losses']['warm'])
    assert np.all(scores.max(axis=1)-scores[np.arange(24),choices['warm']]<1.e-6)
    for method in ('typed','balanced'):
        verify_masked(prior,data,signs,entry,method)


def problem(index,seed,base):
    rng = np.random.default_rng(9320000+seed+index)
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
    z = dict(duplicates=len(table)-len(set(table)),exact=int(not bad),joint=0,missed=missed,damaged=len(bad)-missed,changes=0,stable=0,moved=0,kept=0)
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
            assert ('partials' in update)==(side in ('same','both'))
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
        for field in ('exact','missed','damaged','retrieved','hidden','duplicates'):
            assert z[field]%2==0
            z[field] //= 2
    checks = {}
    for side in SIDES:
        z = groups[side+'/balanced']
        if side=='same':
            checks[side] = z['joint']==768 and z['exact']==12
        else:
            checks[side] = z['exact']>=10 and 20*z['joint']>=19*768 and all(
                z[den]>0 and 20*z[num]>=19*z[den] for num,den in [('moved','changes'),('kept','stable')])
    sums = {m:sum(groups[s+'/'+m]['joint'] for s in SIDES[1:]) for m in METHODS}
    checks['protected'] = sum(groups[s+'/balanced']['damaged']-groups[s+'/warm']['damaged'] for s in SIDES[1:])<0
    checks['advantage'] = sums['balanced']>=sums['repair'] and all(sums['balanced']>sums[m] for m in ('typed','warm'))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,sums=sums,keep=all(checks.values()))
    print('Verified hidden revisits, local swaps, gradients and paired answers.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
