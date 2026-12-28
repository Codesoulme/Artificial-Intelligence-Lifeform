"""Learn per-symbol fast address weights from scalar task feedback."""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reader_1269.train import read, save, digest, SEEDS

MAIN = 'learn'
MODES = (MAIN, 'short', 'reverse', 'blind', 'shuffle')
SIZES = (3,6,12)
COUNT = 12


def signs():
    source = ROOT.parent/'revisit_1383/results'
    assert digest(source/'fit.json') == read(source/'records.json')['fit.json']
    result = (np.asarray(read(source/'fit.json')['theta'][36:])>0).astype(int)
    assert result[:2].tolist()==[0,1]
    return result


def world(n,index):
    rng = np.random.default_rng(9140000+100*n+index)
    symbols = rng.permutation(2*n)
    slots = rng.permutation(2*n)
    questions = []
    for _ in range(32):
        order = rng.permutation(n)
        shift = int(rng.integers(1,n))
        for op in range(n):
            left,right = order[op],order[(op+shift)%n]
            while True:
                logical = rng.integers(4,size=2*n)
                if logical[1]!=index%4 and logical[left]!=logical[right]:
                    break
            logical[n:] %= 2
            memory = np.empty_like(logical)
            memory[slots] = logical
            answer = logical[right if logical[n+op] else left]
            questions.append([*memory,symbols[n+op],symbols[left],symbols[right],answer])
    return symbols,slots,np.asarray(questions)


def batch(rows,gates):
    state = rows[:,:-4]
    operator,left,right,label = rows[:,-4:].T
    return operator,left,right,(state==label[:,None]).astype(float),gates[state].astype(float)


def gradient(scores,items):
    op,left,right,truth,branch = items
    p = np.exp(scores-scores.max(axis=1,keepdims=True))
    p /= p.sum(axis=1,keepdims=True)
    prefer = (p[op]*branch).sum(1)
    a = (p[left]*truth).sum(1)
    b = (p[right]*truth).sum(1)
    q = (1-prefer)*a+prefer*b+1.e-10
    scale = -1/(len(q)*q)
    dp = np.zeros_like(p)
    np.add.at(dp,op,(scale*(b-a))[:,None]*branch)
    np.add.at(dp,left,(scale*(1-prefer))[:,None]*truth)
    np.add.at(dp,right,(scale*prefer)[:,None]*truth)
    return float(-np.log(q).mean()),p*(dp-(p*dp).sum(axis=1,keepdims=True))


def check(items,width):
    worst = []
    size = width**2
    for point in (np.zeros(size),np.sin(np.arange(size))):
        scores = point.reshape(width,width)
        analytic = gradient(scores,items)[1]
        errors = []
        for i in np.linspace(0,size-1,12,dtype=int):
            change = np.zeros_like(scores)
            change.flat[i] = 1.e-5
            estimate = (gradient(scores+change,items)[0]-gradient(scores-change,items)[0])/2.e-5
            errors.append(abs(estimate-analytic.flat[i]))
        worst.append(float(max(errors)))
    assert max(worst)<1.e-7
    return worst


def fit(rows,gates):
    items = batch(rows,gates)
    width = rows.shape[1]-4
    x = np.zeros((width,width))
    moment = np.zeros_like(x)
    second = np.zeros_like(x)
    curve = []
    for step in range(1,81):
        loss,grad = gradient(x,items)
        if step in (1,11,41):
            curve.append(loss)
        moment = .9*moment+.1*grad
        second = .999*second+.001*grad**2
        x -= .18*(moment/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1.e-8)
    assert np.isfinite(x).all()
    curve.append(gradient(x,items)[0])
    return dict(weights=x.tolist(),loss=curve)


def train():
    gates = signs()
    records = {}
    for n in SIZES:
        for index in range(COUNT):
            _,_,rows = world(n,index)
            mixed = rows.copy()
            mixed[:,-1] = np.random.default_rng(9150000+100*n+index).permutation(rows[:,-1])
            models = {MAIN:fit(rows,gates),'short':fit(rows[:12*n],gates),
                      'reverse':fit(rows,1-gates),'blind':fit(rows,np.full(4,.5)),
                      'shuffle':fit(mixed,gates)}
            errors = check(batch(rows,gates),2*n) if not index else []
            records[f'{n}/{index}'] = dict(models=models,difference=errors)
    return dict(gates=gates.tolist(),records=records)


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
