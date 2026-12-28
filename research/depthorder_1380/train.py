"""Compare depth schedules with identical final-label examples and shared optimizer."""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reader_1269.train import read, save, digest, SEEDS
from chainread_1379.train import batch, training_data, loss_gradient, LEAVES, OPERATORS

MAIN = 'course'
DEPTHS = (1, 2, 4, 16, 64, 256, 1024)
STARTS = tuple(range(81791, 81803))
METHODS = ('double', 'alternate', 'reverse', MAIN)


def single(row):
    memory, base, inner, other, side = row[:5]
    branch = memory[3 + OPERATORS.index(inner)]
    selected = base if branch == side else other
    return [memory, base, inner, other, side, memory[LEAVES.index(selected)]]


def learn_one(theta, observations):
    memory, fields = observations
    count = len(memory)
    examples = np.arange(count)
    addresses = np.exp(theta[:36].reshape(6, 6))
    addresses /= addresses.sum(axis=1, keepdims=True)
    branch = theta[36:]
    base, operator, foil, side = fields[:4]
    sign = 2*side - 1
    label = fields[-1]
    reads = addresses @ memory
    operator_input = reads[examples, operator]
    weight = 1/(1+np.exp(-sign * (operator_input@branch)))
    start = reads[examples, base, label]
    other = reads[examples, foil, label]
    prob = weight * start + (1-weight) * other
    loss = -np.log(prob).mean()
    prob_grad = -1/(count*prob)
    gate_grad = prob_grad * (start-other) * weight*(1-weight) * sign
    read_grad = np.zeros_like(reads)
    read_grad[examples, base, label] = prob_grad*weight
    read_grad[examples, foil, label] = prob_grad*(1-weight)
    read_grad[examples, operator] = gate_grad[:,None]*branch
    derivative = np.einsum('btv,bsv->ts',read_grad,memory)
    location_grad = addresses * (derivative-(addresses*derivative).sum(axis=1,keepdims=True))
    return float(loss), np.r_[location_grad.ravel(), operator_input.T@gate_grad]


def lesson(name,step):
    if name == 'course':
        return step <= 60
    if name == 'reverse':
        return step > 60
    if name == 'alternate':
        return step % 2 == 1
    assert name == 'double'
    return False


def fit(seed, name, one, two):
    theta = np.random.default_rng(seed).normal(0, .06, 40)
    mean = np.zeros(40)
    variance = np.zeros(40)
    curve = []
    for step in range(1,121):
        loss, grad = learn_one(theta, one) if lesson(name, step) else loss_gradient(theta, two)
        if step in (1, 30, 60, 61, 90, 120):
            curve.append([step, loss])
        mean = .9*mean+.1*grad
        variance = .999*variance+.001*grad**2
        theta -= .11*(mean/(1-.9**step))/(np.sqrt(variance/(1-.999**step))+1e-8)
    assert np.isfinite(theta).all()
    return dict(theta=theta.tolist(), curve=curve, losses=[learn_one(theta,one)[0],loss_gradient(theta,two)[0]])


def train():
    rows = training_data()[:192]
    one = batch([single(row) for row in rows])
    two = batch(rows)
    models = {name:{str(seed):fit(seed,name,one,two) for seed in STARTS} for name in METHODS}
    return dict(rows=rows,models=models)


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
