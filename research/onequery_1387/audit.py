"""Independently verify questions, choices, exact random expectation and tree scores."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from train import ROOT,read
from softassign_1386.audit import source, respond, check_update, generate as previous, solve, metrics

SIDES = ('same','fact','op','both')
METHODS = ('active','random','quiet','balanced','repair','direct')


def generate(index,base):
    rng = np.random.default_rng(9418700+index)
    n = 3 if index<12 else 5
    permutations = [rng.permutation(12)[:n],rng.permutation(12)[:n]+12]
    layouts = []
    for case in range(4):
        changed = base.copy()
        for bit,indices in enumerate(permutations):
            if case & (1<<bit):
                for offset,target in enumerate(indices):
                    changed[target] = base[indices[(offset+1)%n]]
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


def problem(index,seed,base):
    rng = np.random.default_rng(9420000+seed+index)
    logical = rng.integers(0,4,(32,24))
    logical[:,1] = index%4
    logical[:,12:] &= 1
    states = np.tile(logical,(13,1,1))
    for k in range(12):
        states[1+k,:,12+k] = 1-logical[:,12+k]
    return states[:,:,np.argsort(base)],12+rng.integers(12,size=(32,127)),rng.integers(12,size=(32,128))


def menu(index,base):
    rng = np.random.default_rng(9438700+index)
    inputs = []
    for _ in range(256):
        state = rng.integers(0,4,24)
        state[12:] &= 1
        while state[1]==index%4:
            state[1] = rng.integers(0,4)
        op = 12+int(rng.integers(12))
        leaves = rng.permutation(12)
        inputs.append(state[np.argsort(base)].tolist()+[op,int(leaves[0]),int(leaves[1])])
    return inputs,int(rng.integers(256))


def verify(entry,inputs,labels,questions,draw,actual,signs):
    candidates = entry['source']['selected']
    pair = [candidates['balanced'],candidates['repair']]
    errors = [sum(x!=y for x,y in zip(respond(t,inputs,signs),labels,strict=True)) for t in pair]
    default = errors.index(min(errors))
    selected = {key:candidates[key] for key in ('balanced','repair','direct')}
    selected['quiet'] = pair[default]
    truth = respond(actual,questions,signs)
    replies = [respond(t,questions,signs) for t in pair]
    diff = [k for k in range(256) if replies[0][k]!=replies[1][k]]
    def decide(k):
        if replies[0][k]!=replies[1][k]:
            for j in range(2):
                if replies[j][k]==truth[k]:
                    return j
        return default
    for name in ('active','random'):
        log = []
        chosen = default
        if diff:
            index = diff[0] if name=='active' else draw
            log = [index,truth[index]]
            chosen = decide(index)
        assert entry['policies'][name]==dict(log=log,choice=chosen,errors=errors,conflicts=len(diff))
        selected[name] = pair[chosen]
    assert selected==entry['selected']
    return sum(map(decide,range(256))),int(bool(diff))


def diagnostic(fit,bases,signs):
    old = read(ROOT.parent/'softassign_1386/results/fit.json')['records'][9]
    layouts,inputs = previous(9,bases[9])
    questions,draw = menu(9,bases[9])
    for k,side in ((1,'fact'),(3,'both')):
        row = fit['diagnostic'][side]
        assert row['source']==old['updates'][side]
        verify(row,inputs,old['answers'][k],questions,draw,layouts[k],signs)


def audit(root):
    source_fit = read(ROOT.parent/'softbind_1384/results/fit.json')
    fit = read(root/'fit.json')
    bases = [source(i,source_fit['records']) for i in range(12)]
    assert fit['bank']==sorted(bases) and len(fit['records'])==24
    assert fit['gates']==source_fit['gates'] and fit['gates'][:2]==[0,1]
    signs = np.asarray(fit['gates'])
    outputs = {s:read(root/f'{s}.json.gz') for s in (282000,283000)}
    assert all(raw['seed']==s and len(raw['results'])==24 for s,raw in outputs.items())
    diagnostic(fit,bases,signs)
    expected = available = missed = asked = 0
    decisions = {}
    groups = {s+'/'+m:Counter() for s in SIDES for m in METHODS}
    for index,record in enumerate(fit['records']):
        base = bases[index%12]
        questions,draw = menu(index,base)
        assert draw==record['draw']
        layouts,inputs = generate(index,base)
        labels = [respond(layout,inputs,[0,1,0,0]) for layout in layouts]
        assert record['inputs']==inputs and record['answers']==labels
        for k,side in enumerate(SIDES):
            update = record['updates'][side]
            count,ask = verify(update,inputs,labels[k],questions,draw,layouts[k],signs)
            asked += ask
            picked = update['selected']
            possible = layouts[k] in (picked['balanced'],picked['repair'])
            available += int(possible)
            missed += int(possible and picked['active']!=layouts[k])
            check_update(update['source'],fit['bank'],inputs,labels[k],signs)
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
                if k:
                    expected += count*measures['repair']['joint']+(256-count)*measures['balanced']['joint']
                decisions[f'{seed}/{index}/{side}'] = dict(metrics=measures,hidden=hidden,retrieved=retrieved,
                                                         repair_draws=count,asked=ask,random_asked=ask)
    assert decisions==read(root/'decisions.json.gz')
    for z in groups.values():
        for field in ('exact','missed','damaged','retrieved','hidden','duplicates'):
            assert z[field]%2==0
            z[field] //= 2
    checks = {}
    for side in SIDES:
        z = groups[side+'/active']
        if side=='same':
            checks[side] = z['joint']==1536 and z['exact']==24
        else:
            checks[side] = z['exact']>=20 and 20*z['joint']>=19*1536 and all(
                z[den]>0 and 20*z[num]>=19*z[den] for num,den in [('moved','changes'),('kept','stable')])
    sums = {m:sum(groups[s+'/'+m]['joint'] for s in SIDES[1:]) for m in METHODS}
    checks.update(found=not missed,queried=asked>0,advantage=(
        all(sums['active']>sums[m] for m in ('random','quiet')) and expected<sums['active']*256
        and all(sums['active']>=sums[m] for m in ('balanced','repair'))))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,sums=sums,keep=all(checks.values()),
                                        questions=asked,missed=missed,available=available,random_total=expected)
    print('Verified all candidate questions, paired answers and uniform expectations.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
