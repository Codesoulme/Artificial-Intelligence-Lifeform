"""Independently verify questions, choices, compatible assignments and tree scores."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from train import ROOT,read
from softassign_1386.audit import source, respond, check_update, generate as old_generate, solve, metrics

from onequery_1387.audit import generate as previous,menu as old_menu

SIDES = ('same','fact','op','both')
METHODS = ('expanded','random','quiet','pair','balanced','repair','direct')


def generate(index,base):
    rng = np.random.default_rng(9518800+index)
    n = 4 if index<12 else 6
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
    for _ in range(5):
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
    rng = np.random.default_rng(9520000+seed+index)
    logical = rng.integers(0,4,(32,24))
    logical[:,1] = index%4
    logical[:,12:] &= 1
    states = np.tile(logical,(13,1,1))
    for k in range(12):
        states[1+k,:,12+k] = 1-logical[:,12+k]
    return states[:,:,np.argsort(base)],12+rng.integers(12,size=(32,127)),rng.integers(12,size=(32,128))


def menu(index,base):
    rng = np.random.default_rng(9538800+index)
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


def alternatives(options):
    schedule = sorted(range(12),key=lambda i:len(options[i]))
    selected = [None]*12
    def visit(depth):
        if depth==12:
            yield selected.copy()
            return
        index = schedule[depth]
        for slot in options[index]:
            if slot not in selected:
                selected[index] = slot
                yield from visit(depth+1)
                selected[index] = None
    return list(visit(0))


def verify(entry,inputs,labels,questions,draw,actual,signs):
    proposals = entry['source']['selected']
    base = proposals['balanced']
    alt = proposals['repair']
    options = []
    for op in range(12,24):
        subset = [(x,y) for x,y in zip(inputs,labels,strict=True) if x[-3]==op]
        valid = []
        for pos in sorted(proposals['direct'][12:]):
            if all(row[base[row[-1] if signs[row[pos]] else row[-2]]]==v for row,v in subset):
                valid.append(pos)
        options.append(valid)
    assert options==entry['edges']
    tables = [base[:12]+suffix for suffix in alternatives(options)]
    def pick(eligible):
        def cost(table):
            return sum(a!=b for a,b in zip(base,table,strict=True)),table
        return min(eligible,key=cost) if eligible else base
    initial = pick(tables)
    truth = respond(actual,questions,signs)
    votes = [respond(t,questions,signs) for t in tables]
    output = {m:proposals[m] for m in ('direct','repair','balanced')}
    output['quiet'] = initial
    scores = [sum(v*v for v in Counter(column).values()) for column in zip(*votes)]
    ask = int(bool(scores and min(scores)<len(tables)**2))
    for name in ('expanded','random'):
        log = []
        remaining = tables
        if ask:
            question = draw if name=='random' else scores.index(min(scores))
            log = [question,truth[question]]
            remaining = [table for table,p in zip(tables,votes,strict=True) if p[question]==truth[question]]
        output[name] = pick(remaining)
        assert entry['policies'][name]==dict(count=len(tables),remaining=len(remaining),log=log,
                                             choice=output[name],initial=initial)
    costs = [sum(x!=y for x,y in zip(respond(t,inputs,signs),labels,strict=True)) for t in (base,alt)]
    predictions = [respond(t,questions,signs) for t in (base,alt)]
    conflicts = [i for i in range(256) if predictions[0][i]!=predictions[1][i]]
    chosen = costs.index(min(costs))
    log = []
    if conflicts:
        q = conflicts[0]
        log = [q,truth[q]]
        for k in range(2):
            if predictions[k][q]==truth[q]:
                chosen = k
    assert entry['route']==dict(errors=costs,choice=chosen,conflicts=len(conflicts),log=log)
    output['pair'] = (base,alt)[chosen]
    assert output==entry['selected']
    return int(actual in tables),ask,sum(a!=b for a,b in zip(base[:12],actual[:12],strict=True))


def diagnostic(fit,bases,signs):
    previous_result = read(ROOT.parent/'onequery_1387/results/fit.json')['records'][23]['updates']['both']
    tables,x = previous(23,bases[11])
    y = respond(tables[3],x,signs)
    questions,draw = old_menu(23,bases[11])
    row = fit['diagnostic']
    assert row['source']==previous_result['source']
    verify(row,x,y,questions,draw,tables[3],signs)
    assert row['recovered']==(row['selected']['expanded']==tables[3])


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
    available = asked = 0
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
            possible,ask,facts = verify(update,inputs,labels[k],questions,draw,layouts[k],signs)
            asked += ask
            available += possible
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
                decisions[f'{seed}/{index}/{side}'] = dict(metrics=measures,hidden=hidden,retrieved=retrieved,
                                                         possible=possible,facts=facts,asked=ask,random_asked=ask)
    assert decisions==read(root/'decisions.json.gz')
    for z in groups.values():
        for field in ('exact','missed','damaged','retrieved','hidden','duplicates'):
            assert z[field]%2==0
            z[field] //= 2
    checks = {}
    for side in SIDES:
        z = groups[side+'/expanded']
        if side=='same':
            checks[side] = z['joint']==1536 and z['exact']==24
        else:
            checks[side] = z['exact']>=20 and 20*z['joint']>=19*1536 and all(
                z[den]>0 and 20*z[num]>=19*z[den] for num,den in [('moved','changes'),('kept','stable')])
    sums = {m:sum(groups[s+'/'+m]['joint'] for s in SIDES[1:]) for m in METHODS}
    checks.update(replay=fit['diagnostic']['recovered'],queried=asked>0,
                  protected=sum(groups[s+'/expanded']['damaged']-groups[s+'/pair']['damaged'] for s in SIDES[1:])<=0,
                  advantage=all(sums['expanded']>sums[m] for m in ('random','quiet','pair','balanced')))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,sums=sums,keep=all(checks.values()),
                                        questions=asked,available=available)
    print('Verified feasible assignments, query costs, prior training and held-out answers.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
