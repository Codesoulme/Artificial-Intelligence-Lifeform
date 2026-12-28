"""Fit shared address and branch logits by final answer likelihood on two-level trees."""
from itertools import permutations, product
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reader_1269.train import read, save, digest, SEEDS

MAIN = 'hard'
DEPTHS = (1, 2, 4, 16, 64, 256, 1024)
STARTS = (81791, 81792, 81793)
SYMBOLS = ['晴湾', '甲', '青岚', '丙', '乙', '素川']
LEAVES = [1, 4, 3]
OPERATORS = [2, 5, 0]


def training_data():
    rng = np.random.default_rng(8561790)
    facts = [list(row) for row in permutations(range(4), 3) if row[1] != 0]
    roles = [list(row) for row in product(range(2), repeat=3) if sum(row)%2 == 0]
    examples = []
    for _ in range(768):
        values = facts[int(rng.integers(len(facts)))]
        bits = roles[int(rng.integers(len(roles)))]
        base, other, last = rng.permutation(3).tolist()
        inner, outer = rng.permutation(3).tolist()[:2]
        side, end = rng.integers(2, size=2).tolist()
        result = base if bits[inner] == side else other
        if bits[outer] != end:
            result = last
        examples.append([values+bits, LEAVES[base], OPERATORS[inner], LEAVES[other],
                         side, OPERATORS[outer], LEAVES[last], end, values[result]])
    return examples


def batch(rows):
    memory = np.eye(4)[np.array([r[0] for r in rows])]
    fields = np.array([r[1:] for r in rows]).T
    return memory, fields


def softmax(logits):
    ex = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return ex / ex.sum(axis=-1, keepdims=True)


def loss_gradient(theta, observations):
    memory, fields = observations
    count = len(memory)
    address = softmax(theta[:36].reshape(6, 6))
    branch = theta[36:]
    example = np.arange(count)
    lookup = address @ memory
    value = lookup[example, fields[0]]
    tape = []
    for offset in (1, 4):
        operator, leaf, side = fields[offset:offset+3]
        gate_input = lookup[example, operator]
        other = lookup[example, leaf]
        sign = (2*side-1)[:, None]
        keep = 1/(1+np.exp(-sign*(gate_input@branch)[:, None]))
        tape.append((operator, leaf, sign, keep, gate_input, value-other))
        value = other + keep*(value-other)
    prob = value[example, fields[-1]]
    loss = -np.log(prob).mean()
    grad = np.zeros_like(value)
    grad[example, fields[-1]] = -1/(count*prob)
    reads = np.zeros_like(lookup)
    branch_grad = np.zeros(4)
    for operator, leaf, sign, keep, gate_input, delta in reversed(tape):
        dlogit = (grad*delta).sum(axis=1, keepdims=True) * sign * keep*(1-keep)
        branch_grad += (gate_input*dlogit).sum(axis=0)
        reads[example, operator] += dlogit*branch
        reads[example, leaf] += grad*(1-keep)
        grad = grad*keep
    reads[example, fields[0]] += grad
    derivative = np.einsum('btv,bsv->ts', reads, memory)
    derivative = address*(derivative-(address*derivative).sum(axis=1, keepdims=True))
    return float(loss), np.r_[derivative.ravel(), branch_grad]


def fit(seed, observations):
    theta = np.random.default_rng(seed).normal(0, .06, 40)
    initial = theta.tolist()
    mean, variance = np.zeros(40), np.zeros(40)
    history = []
    for step in range(1, 161):
        loss, gradient = loss_gradient(theta, observations)
        if step == 1 or step % 20 == 0:
            history.append([step-1, loss])
        mean = .9*mean + .1*gradient
        variance = .999*variance + .001*gradient**2
        theta -= .11*(mean/(1-.9**step))/(np.sqrt(variance/(1-.999**step))+1e-8)
    history.append([160, loss_gradient(theta, observations)[0]])
    assert np.isfinite(theta).all()
    return dict(initial=initial, theta=theta.tolist(), curve=history)


def train():
    rows = training_data()
    observations = batch(rows)
    models = {str(seed): fit(seed, observations) for seed in STARTS}
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(tuple(row[0][:3]), []).append(index)
    random = np.random.default_rng(8561791)
    shuffled = [row.copy() for row in rows]
    for triple in sorted(groups):
        indices = groups[triple]
        for dest, source in zip(indices, random.permutation(indices), strict=True):
            shuffled[dest][-1] = rows[source][-1]
            assert shuffled[dest][-1] in triple
    return dict(rows=rows, models=models, shuffled=fit(STARTS[0],batch(shuffled)))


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
