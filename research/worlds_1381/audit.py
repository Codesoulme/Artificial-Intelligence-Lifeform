"""Verify symbol permutations, supervision, fresh values, and every tree by scalar descent."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from train import ROOT, read


METHODS = ('course','double','alternate','reverse')
DEPTHS = (1,3,6,10)


def final_loss(weights, rows):
    scores = weights[:36].reshape(6, 6)
    addresses = np.exp(scores)
    addresses /= addresses.sum(axis=1, keepdims=True)
    memory = np.eye(4)[np.array([row[0] for row in rows])]
    symbols = np.einsum('ij,njk->nik', addresses, memory)
    fields = np.array([row[1:] for row in rows])
    example = np.arange(len(rows))
    label = fields[:, -1]
    probability = symbols[example, fields[:, 0], label]
    for offset in range(1, fields.shape[1]-1, 3):
        operator, alternative, side = fields[:, offset:offset+3].T
        logit = symbols[example, operator] @ weights[36:]
        keep = 1/(1+np.exp((1-2*side)*logit))
        other = symbols[example, alternative, label]
        probability = keep*probability + (1-keep)*other
    return float(-np.mean(np.log(probability)))


def check_training(index,record):
    scene = record['scene']
    symbols = scene['symbols']
    slots = scene['slots']
    assert sorted(symbols)==sorted(slots)==list(range(6))
    mapping = {symbol:slot for symbol,slot in zip(symbols,slots,strict=True)}
    assert len(scene['examples'])==192
    for short,long in scene['examples']:
        memory,base,inner,alternative,side,outer,last,end,y = long
        assert short[:-1]==long[:5]
        assert {base,alternative,last}==set(symbols[:3])
        assert {inner,outer}<set(symbols[3:]) and inner!=outer
        assert memory[slots[1]]!=index%4
        assert len({memory[i] for i in slots[:3]})==3
        assert sum(memory[i] for i in slots[3:])%2==0
        temp = memory[mapping[base if memory[mapping[inner]]==side else alternative]]
        assert temp==short[-1]
        assert y==(temp if memory[mapping[outer]]==end else memory[mapping[last]])
    brief,full = zip(*scene['examples'],strict=True)
    start = np.random.default_rng(83181+index).normal(0,.06,40)
    assert set(record['models'])==set(METHODS)
    for method,fit in record['models'].items():
        weights = np.asarray(fit['theta'])
        first = final_loss(start,brief) if method in ('course','alternate') else final_loss(start,full)
        assert abs(first-fit['curve'][0][1])<1e-9
        expected = [final_loss(weights,brief),final_loss(weights,full)]
        assert np.max(np.abs(np.asarray(fit['losses'])-expected))<1e-9
    return [mapping[i] for i in range(6)]


def verify_states(index, slots, memory):
    valid = [list(x) for x in permutations(range(4),3) if x[1]==index%4]
    assert len(memory)==4
    for branch,plane in enumerate(memory):
        assert len(plane)==24
        for row,values in enumerate(plane):
            bits = [[0,0,1],[0,1,0],[1,0,0],[1,1,1]][row%4].copy()
            if branch:
                bits[branch-1] ^= 1
            assert [values[i] for i in slots]==valid[row//4]+bits


def query(seed,index,depth,symbols):
    gen = np.random.default_rng(8818100+int(seed)+index*100+depth)
    inside = gen.integers(3,size=(24,(1<<depth)-1))
    outside = gen.integers(3,size=(24,1<<depth))
    bank = np.asarray(symbols)
    return bank[np.hstack([inside+3,outside])].tolist()


def descent(memory,tree,depth,slots,choices):
    position = 1
    for _ in range(depth):
        op = tree[position-1]
        direction = choices[memory[slots[op]]]
        position = position*2+direction
    return memory[slots[tree[position-1]]]


def calculate(memory,trees,depth,addresses,decisions):
    return [[descent(row,tree,depth,addresses,decisions)
             for row,tree in zip(layer,trees,strict=True)] for layer in memory]


def audit(root):
    worlds = read(root/'fit.json')['worlds']
    rows = read(root/'decisions.json.gz')
    assert set(worlds)==set(map(str,range(16))) and len(rows)==128
    groups = {m:dict(passed=[],located=[],counts={}) for m in METHODS}
    seeds = ('282000','283000')
    raw = {seed:read(root/(seed+'.json.gz')) for seed in seeds}
    coverage = []
    for index in range(16):
        name = str(index)
        record = worlds[name]
        scene = record['scene']
        mapping = check_training(index,record)
        readers = {}
        for method,fit in record['models'].items():
            vector = fit['theta']
            indices = [max(range(6),key=vector[i:i+6].__getitem__) for i in range(0,36,6)]
            directions = [int(v>0) for v in vector[36:]]
            readers[method] = (indices,directions)
            if mapping==indices and vector[36]<0<vector[37]:
                groups[method]['located'].append(index)
            groups[method]['counts'][name] = 0
        for seed in seeds:
            panel = raw[seed]['panels'][name]
            assert raw[seed]['seed']==int(seed)
            memory = panel['states']
            verify_states(index,scene['slots'],memory)
            for depth in DEPTHS:
                trees = query(seed,index,depth,scene['symbols'])
                expected = calculate(memory,trees,depth,mapping,[0,1])
                change = np.not_equal(expected[1:],expected[0])
                count = int(change.sum())
                coverage.append(count)
                metrics = {}
                for method,(order,signs) in readers.items():
                    answers = calculate(memory,trees,depth,order,signs)
                    assert answers==panel['results'][str(depth)][method]
                    wrong = np.not_equal(answers,expected)
                    correct = ~(wrong[0]|wrong[1:])
                    joint = 24-int(wrong.any(0).sum())
                    groups[method]['counts'][name] += joint
                    metrics[method] = dict(joint=joint,changed=int((correct&change).sum()),
                                           stable=int((correct&~change).sum()))
                assert rows[f'{seed}/{name}/{depth}']==dict(expected=expected,metrics=metrics,changed=count)
        for method,group in groups.items():
            if group['counts'][name]==192:
                group['passed'].append(index)
    perfect = list(range(16))
    course = groups['course']
    checks = dict(coverage=min(coverage)>0 and max(coverage)<72,
                  complete=course['passed']==course['located']==perfect,
                  advantage=len(course['passed'])>max(len(groups[m]['passed']) for m in METHODS[1:]))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified all shuffled layouts, four-state interventions and full tree answers.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
