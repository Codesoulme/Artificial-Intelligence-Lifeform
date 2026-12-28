"""Replay each query using explicit permutations and independently descend the held-out trees."""
from itertools import permutations, product
from pathlib import Path
import sys

import numpy as np
from train import ROOT, read


def layout(index):
    rng = np.random.default_rng(8818200+index)
    tokens = rng.permutation(6).tolist()
    order = rng.permutation(6).tolist()
    return rng,tokens,order


def verify_record(index,record,sign):
    rng,tokens,order = layout(index)
    truth = [order[tokens.index(k)] for k in range(6)]
    inputs,labels = [],[]
    for _ in range(64):
        facts = rng.permutation(4)[:3].tolist()
        while facts[1]==index%4:
            facts = rng.permutation(4)[:3].tolist()
        bits = rng.integers(0,2,2).tolist()
        bits.append(sum(bits)%2)
        memory = [(facts+bits)[order.index(j)] for j in range(6)]
        op = int(rng.integers(0,3))
        pair = rng.permutation(3).tolist()
        inputs.append([memory,tokens[op+3],tokens[pair[0]],tokens[pair[1]]])
        labels.append(facts[pair[bits[op]]])
    assert inputs==record['inputs']
    bank = list(permutations(range(6)))
    def resolve(state,operation,left,right):
        return [state[positions[right if sign[state[positions[operation]]] else left]] for positions in bank]
    answers = np.array([resolve(*row) for row in inputs])
    result = {}
    for method in ('active','ordered'):
        selected = list(range(len(bank)))
        steps = []
        for turn in range(8):
            if len(selected)==1:
                break
            if method=='ordered':
                question = turn
            else:
                losses = [sum(int(x)**2 for x in np.bincount(row)) for row in answers[:,selected]]
                if min(losses)==len(selected)**2:
                    break
                question = losses.index(min(losses))
            reply = labels[question]
            selected = [j for j in selected if answers[question,j]==reply]
            steps.append([question,reply,len(selected)])
        binding = list(bank[selected[0]]) if len(selected)==1 else None
        assert binding is None or binding==truth
        result[method] = dict(binding=binding,log=steps)
    assert record['updates']==result
    return result,truth


def held(seed,index,tokens,order,addresses,sign):
    facts = [list(row) for row in permutations(range(4),3) if row[1]==index%4]
    roles = [list(row) for row in product(range(2),repeat=3) if sum(row)%2==1]
    worlds = []
    for branch in range(4):
        states = []
        for values in facts:
            for bits in roles:
                raw = values+bits
                if branch:
                    raw[branch+2] ^= 1
                states.append([raw[order.index(k)] for k in range(6)])
        worlds.append(states)
    outputs = {method:{} if mapping is not None else None for method,mapping in addresses.items()}
    for depth in (3,7):
        rng = np.random.default_rng(8888100+int(seed)+index*100+depth)
        width = 1<<depth
        operations = rng.integers(0,3,(24,width-1))
        leaves = rng.integers(0,3,(24,width))
        for method,mapping in addresses.items():
            if mapping is None:
                continue
            def answer(row,bank):
                position = 1
                for _ in range(depth):
                    code = tokens[3+operations[row,position-1]]
                    value = bank[mapping[code]]
                    direction = value if method=='truth' else sign[value]
                    position = 2*position+direction
                return bank[mapping[tokens[leaves[row,position-width]]]]
            outputs[method][str(depth)] = [[answer(i,s) for i,s in enumerate(plane)] for plane in worlds]
    return outputs


def totals(values,correct):
    if values is None:
        return dict(answered=0,joint=0,wrong=0)
    mismatch = np.array([np.not_equal(values[k],correct[k]) for k in ('3','7')])
    return dict(answered=48,joint=48-int(mismatch.any(axis=1).sum()),wrong=int(mismatch.sum()))


def audit(root):
    prior = read(ROOT.parent/'worlds_1381/results/fit.json')['worlds']['0']
    fit = read(root/'fit.json')
    assert fit['theta']==prior['models']['course']['theta'] and len(fit['records'])==24
    theta = fit['theta']
    sign = [int(x>0) for x in theta[36:]]
    assert sign[:2]==[0,1]
    frozen = [max(range(6),key=theta[i:i+6].__getitem__) for i in range(0,36,6)]
    checked = []
    for index,record in enumerate(fit['records']):
        checked.append(verify_record(index,record,sign))
    latest = frozen
    for update,_ in checked:
        latest = update['active']['binding'] or latest
    decisions = read(root/'decisions.json.gz')
    groups = {key:dict(answered=0,joint=0,wrong=0) for key in ('active','ordered','frozen','latest')}
    for method in ('active','ordered'):
        groups[method].update(errors=0,bound=sum(x[method]['binding'] is not None for x,_ in checked),
                              questions=sum(len(x[method]['log']) for x,_ in checked))
    assert len(decisions)==50
    preserved = True
    for seed in ('282000','283000'):
        raw = read(root/(seed+'.json.gz'))
        assert raw['seed']==int(seed) and len(raw['results'])==24
        for index in range(25):
            if index==24:
                scene = prior['scene']
                tokens,order = scene['symbols'],scene['slots']
                truth = [order[tokens.index(k)] for k in range(6)]
                addresses = dict(before=frozen,after=frozen,latest=latest,truth=truth)
                record = raw['old']
            else:
                _,tokens,order = layout(index)
                updates,truth = checked[index]
                original = updates['active']['binding']
                addresses = dict(active=original,immediate=original,ordered=updates['ordered']['binding'],
                                 frozen=frozen,latest=latest,truth=truth)
                record = raw['results'][index]
            predictions = held(seed,index,tokens,order,addresses,sign)
            gold = predictions.pop('truth')
            assert predictions==record
            metrics = {k:totals(v,gold) for k,v in record.items()}
            assert decisions[f'{seed}/{index}']==dict(metrics=metrics,retained=True)
            if index==24:
                preserved &= metrics['after']['joint']==48
            else:
                for key,aggregate in groups.items():
                    for field,value in metrics[key].items():
                        aggregate[field]+=value
    active,ordered = groups['active'],groups['ordered']
    checks = dict(complete=active['bound']==24 and active['joint']==2304,
                  budget=ordered['questions']>active['questions'] and ordered['bound']<active['bound'],
                  retention=preserved,benefit=active['joint']>max(groups[m]['joint'] for m in ('ordered','latest','frozen')))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified independent candidate counts, query choices, returned contexts and each four-state tree.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
