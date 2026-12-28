"""Train masked differentiable address maps through alternating column and row normalization."""
from itertools import combinations
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reader_1269.train import read, save, digest, SEEDS
from softbind_1384.train import world, batch, gradient

MAIN = 'balanced'
MODES = (MAIN,'typed','direct','warm','repair')
SIDES = ('same','fact','op','both')
PAIRS = [pair for start in (0,12) for pair in combinations(range(start,start+12),2)]


def original(index):
    names,places,examples = world(12,index)
    order = np.r_[np.unique(examples[:,-3:-1]),np.unique(examples[:,-4])]
    assert sorted(order)==list(range(24))
    return order,places[np.argsort(names)][order]


def archive():
    root = ROOT.parent/'softbind_1384/results'
    assert digest(root/'fit.json')==read(root/'records.json')['fit.json']
    fit = read(root/'fit.json')
    stored = []
    for index in range(12):
        order = original(index)[0]
        model = fit['records']['12/'+str(index)]['models']['learn']
        stored.append(np.argmax(model['weights'],axis=1)[order].tolist())
    assert len(set(map(tuple,stored)))==12
    return sorted(stored),np.array(fit['gates'])


def episode(index):
    source = original(index)[1]
    rng = np.random.default_rng(9318600+index)
    facts,ops = rng.permutation(12)[:3],rng.permutation(12)[:3]+12
    tables = np.tile(source,(4,1))
    for side in (1,3):
        tables[side,facts] = source[np.roll(facts,-1)]
    for side in (2,3):
        tables[side,ops] = source[np.roll(ops,-1)]
    rows = []
    for _ in range(6):
        left = rng.permutation(12)
        shift = int(rng.integers(1,12))
        for op in range(12):
            state = rng.integers(4,size=24)
            state[12:] %= 2
            while state[1]==index%4:
                state[1] = rng.integers(4)
            physical = np.empty_like(state)
            physical[source] = state
            rows.append([*physical,op+12,left[op],left[(op+shift)%12]])
    inputs = np.asarray(rows)
    labels = predict(tables,inputs,np.array([0,1,0,0]))
    return tables,inputs,labels


def predict(tables,inputs,gates):
    op,left,right = inputs[:,-3:].T
    k = np.arange(len(inputs))
    direction = gates[inputs[k,tables[:,op]]]
    term = np.where(direction,tables[:,right],tables[:,left])
    return inputs[k,term]


def repair(current,miss,inputs,feedback,gates):
    trace = []
    selected = current.copy()
    for _ in range(4):
        candidates = np.tile(selected,(len(PAIRS),1))
        for k,(a,b) in enumerate(PAIRS):
            candidates[k,[a,b]] = selected[[b,a]]
        costs = (predict(candidates,inputs,gates)!=feedback).sum(1)
        best = int(costs.min())
        tied = np.flatnonzero(costs==best)
        trace.append([miss,best,tied.tolist()])
        if best>=miss:
            break
        selected,miss = candidates[tied[0]],best
    return selected.tolist(),trace


def adapt(items,prior):
    scores = np.zeros((24,24))
    if prior is not None:
        scores[np.arange(24),prior] = np.log(69.)
    first,second = np.zeros_like(scores),np.zeros_like(scores)
    losses = []
    for step in range(1,81):
        loss,grad = gradient(scores,items)
        if step==1:
            losses.append(loss)
        first = .9*first+.1*grad
        second = .999*second+.001*grad**2
        scores -= .18*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1.e-8)
    losses.append(gradient(scores,items)[0])
    return scores.argmax(1).tolist(),losses


def coupled(scores,allowed,items,rounds):
    operator,left,right,target,gates = items
    x = np.where(allowed,scores,-np.inf)
    mass = np.exp(x-x.max(1,keepdims=True))
    p = mass/mass.sum(1,keepdims=True)
    initial = p
    stack = []
    for axis in [0,1]*rounds:
        total = p.sum(axis,keepdims=True)
        p = p/total
        stack.append((axis,p,total))
    a = (target*p[left]).sum(1)
    b = (target*p[right]).sum(1)
    prefer = (gates*p[operator]).sum(1)
    q = (1-prefer)*a+prefer*b+1.e-10
    scale = -1/(len(q)*q)
    deriv = np.zeros_like(p)
    np.add.at(deriv,left,target*(scale*(1-prefer))[:,None])
    np.add.at(deriv,right,target*(scale*prefer)[:,None])
    np.add.at(deriv,operator,gates*(scale*(b-a))[:,None])
    for axis,prob,norm in reversed(stack):
        deriv = (deriv-(deriv*prob).sum(axis,keepdims=True))/norm
    grad = initial*(deriv-(deriv*initial).sum(1,keepdims=True))
    return float(-np.log(q).mean()),grad,p


def start(prior):
    init = np.zeros((24,24))
    init[np.arange(24),prior] = np.log(33.)
    mask = np.zeros_like(init,bool)
    mask[:12,prior[:12]] = True
    mask[12:,prior[12:]] = True
    return init,mask


def partials(items,prior):
    initial,mask = start(prior)
    initial += .1*np.sin(np.arange(576).reshape(24,24))
    grad = coupled(initial,mask,items,6)[1]
    coords = np.flatnonzero(mask)[np.linspace(0,287,8,dtype=int)]
    errors = []
    for cell in coords:
        delta = np.zeros_like(initial)
        delta.flat[cell] = 1.e-5
        plus,minus = [coupled(initial+shift,mask,items,6)[0] for shift in (delta,-delta)]
        errors.append(float(abs((plus-minus)/2.e-5-grad.flat[cell])))
    assert max(errors)<1.e-7
    return errors


def constrained(items,prior,rounds):
    scores,mask = start(prior)
    first,second = np.zeros_like(scores),np.zeros_like(scores)
    for step in range(1,81):
        loss,grad,_ = coupled(scores,mask,items,rounds)
        if step==1:
            before = loss
        first = .9*first+.1*grad
        second = .999*second+.001*grad**2
        scores -= .18*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1.e-8)
    after,_,prob = coupled(scores,mask,items,rounds)
    assert np.isfinite(prob).all() and not prob[~mask].any()
    return prob.argmax(1).tolist(),[before,after],float(abs(prob.sum(0)-1).max())


def update(bank,gates,inputs,feedback):
    costs = (predict(bank,inputs,gates)!=feedback).sum(1)
    prior = bank[costs.argmin()]
    local,trace = repair(prior,int(costs.min()),inputs,feedback,gates)
    items = batch(np.column_stack([inputs,feedback]),gates)
    warm,a = adapt(items,prior)
    typed,b,u = constrained(items,prior,0)
    balanced,c,v = constrained(items,prior,6)
    return dict(costs=costs.tolist(),trace=trace,losses=dict(warm=a,typed=b,balanced=c),
                residual=dict(typed=u,balanced=v),
                selected=dict(repair=local,direct=prior.tolist(),warm=warm,typed=typed,balanced=balanced))


def train():
    bank,gates = archive()
    records = []
    for index in range(12):
        _,inputs,labels = episode(index)
        updates = {side:update(np.asarray(bank),gates,inputs,y) for side,y in zip(SIDES,labels,strict=True)}
        for key,k in (('same',0),('both',3)):
            items = batch(np.column_stack([inputs,labels[k]]),gates)
            updates[key]['partials'] = partials(items,np.array(updates[key]['selected']['direct']))
        records.append(dict(inputs=inputs.tolist(),answers=labels.tolist(),updates=updates))
    return dict(bank=bank,gates=gates.tolist(),records=records)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    before=time.perf_counter_ns()
    result=train()
    duration=time.perf_counter_ns()-before
    if len(sys.argv)==1:
        assert result==read(ROOT/'results/fit.json')
    else:
        save(Path(sys.argv[1]),'fit.json',result)
        save(Path(sys.argv[1]),'fit-time.json',dict(ns=duration))
    print('Locked instructions',len(result))
