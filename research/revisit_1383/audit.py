"""Audit hidden pairs, weighted question selection and all subsequent predictions."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from train import ROOT, read
from asklayout_1382.audit import held, totals, layout

BANK = list(permutations(range(6)))
METHODS = ('weighted', 'closed', 'ordered', 'uniform')


def reconstruct(index, known):
    _, tokens, slots = layout(index)
    reference = [slots[tokens.index(i)] for i in range(6)]
    assert reference == known[index]
    for offset in range(3):
        first, second = [(3,4), (3,5), (4,5)][(index+offset) % 3]
        a, b = tokens[first], tokens[second]
        other = reference.copy()
        other[a], other[b] = other[b], other[a]
        if other not in known:
            return tokens, slots, (reference, other)
    raise AssertionError('no admissible alternative')


def evidence(index, symbols, slots, sign):
    rng = np.random.default_rng(8861830+index)
    rows = []
    votes = []
    for _ in range(64):
        values = rng.permutation(4)[:3].tolist()
        while values[1]==index%4:
            values = rng.permutation(4)[:3].tolist()
        bits = rng.integers(0,2,2).tolist()
        logical = values + bits + [sum(bits)%2]
        state = [logical[slots.index(j)] for j in range(6)]
        op = symbols[3+int(rng.integers(0,3))]
        left, right = rng.permutation(symbols[:3])[:2].tolist()
        rows.append([state,op,left,right])
        votes.append([state[mapping[(left,right)[sign[state[mapping[op]]]]]] for mapping in BANK])
    return rows, np.array(votes)


def replay(predictions, truth, familiar, mode):
    members = np.ones(len(BANK),bool)
    if mode=='closed':
        members = familiar.copy()
    weights = 1+28*familiar if mode=='weighted' else np.ones(len(BANK),int)
    trace = []
    for turn in range(6):
        if members.sum() < 2:
            break
        if mode=='ordered':
            question = turn
        else:
            current = weights[members]
            ratings = []
            for row in predictions[:,members]:
                mass = np.bincount(row, weights=current)
                ratings.append(int(mass@mass))
            if min(ratings)==int(sum(current))**2:
                break
            question = ratings.index(min(ratings))
        label = predictions[question,truth]
        members &= predictions[question]==label
        trace.append([question,int(label),int(members.sum()),int((members&familiar).sum())])
    binding = list(BANK[np.flatnonzero(members)[0]]) if members.sum()==1 else None
    return dict(binding=binding,log=trace)


def verify_pair(index,record,known,familiar,sign,raw,decisions,groups):
    symbols,slots,layouts = reconstruct(index,known)
    visible,matrix = evidence(index,symbols,slots,sign)
    assert record['inputs']==visible and len(record['paths'])==2
    gold = {}
    for side,mapping in enumerate(layouts):
        truth = BANK.index(tuple(mapping))
        path = record['paths'][side]
        selected = {'truth':mapping}
        for method in METHODS:
            result = replay(matrix,truth,familiar,method)
            assert result==path[method]
            candidate = result['binding']
            selected[method] = candidate
            group = groups[f'{method}/{side}']
            group['questions'] += len(result['log'])
            category = 'correct' if candidate==mapping else ('unresolved' if candidate is None else 'misbound')
            group[category] += 1
        for seed,stored in raw.items():
            outputs = held(int(seed)+10000,index,symbols,slots,selected,sign)
            actual = outputs.pop('truth')
            assert outputs==stored['results'][index][side]
            if side==0:
                gold[seed]=actual
            else:
                assert actual!=gold[seed]
            scores = {method:totals(value,actual) for method,value in outputs.items()}
            assert decisions[f'{seed}/{index}/{side}']==scores
            for name,metrics in scores.items():
                for field,count in metrics.items():
                    groups[f'{name}/{side}'][field]+=count


def audit(root):
    fit = read(root/'fit.json')
    archive = read(ROOT.parent/'asklayout_1382/results/fit.json')
    known = [r['updates']['active']['binding'] for r in archive['records']]
    assert fit['known']==known and fit['theta']==archive['theta']
    sign = [int(v>0) for v in archive['theta'][36:]]
    assert sign[:2]==[0,1]
    familiar = np.array([list(row) in known for row in BANK])
    assert familiar.sum()==24 and len(fit['records'])==24
    raw = {seed:read(root/(seed+'.json.gz')) for seed in ('282000','283000')}
    assert all(v['seed']==int(k) and len(v['results'])==24 for k,v in raw.items())
    decisions = read(root/'decisions.json.gz')
    assert len(decisions)==96
    groups = {f'{method}/{side}':dict(questions=0,correct=0,misbound=0,unresolved=0,answered=0,joint=0,wrong=0)
              for method in METHODS for side in range(2)}
    for index,record in enumerate(fit['records']):
        verify_pair(index,record,known,familiar,sign,raw,decisions,groups)
    active = [groups['weighted/'+side] for side in ('0','1')]
    uniform = [groups['uniform/'+side] for side in ('0','1')]
    checks = dict(safe=all(r['misbound']==r['wrong']==0 for r in active),
                  full=sum(r['joint'] for r in active)==4608,
                  saved=active[0]['questions']<uniform[0]['questions'],
                  total=sum(r['questions'] for r in active)<=sum(r['questions'] for r in uniform))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified hidden-pair recall, every selected probe, and held-out trees.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
