"""Compare two frozen explanations using a single observed reply."""
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reader_1269.train import read, save, digest, SEEDS
from softassign_1386.train import original, archive, update, SIDES, predict, episode as previous

MAIN = 'active'
MODES = (MAIN,'random','quiet','balanced','repair','direct')


def episode(index):
    source = original(index%12)[1]
    rng = np.random.default_rng(9418700+index)
    size = 3 if index<12 else 5
    facts,ops = rng.permutation(12)[:size],rng.permutation(12)[:size]+12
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


def pool(index):
    rng = np.random.default_rng(9438700+index)
    base = original(index%12)[1]
    items = []
    for _ in range(256):
        state = rng.integers(4,size=24)
        state[12:] %= 2
        while state[1]==index%4:
            state[1] = rng.integers(4)
        physical = np.empty_like(state)
        physical[base] = state
        op = int(rng.integers(12,24))
        left,right = rng.permutation(12)[:2]
        items.append([*physical,op,left,right])
    return np.asarray(items),int(rng.integers(256))


def select(pair,gates,items,labels,menu,draw,ask,active):
    tables = np.asarray(pair)
    errors = (predict(tables,items,gates)!=labels).sum(1)
    choice = int(errors.argmin())
    values = predict(tables,menu,gates)
    conflicts = np.flatnonzero(values[0]!=values[1])
    log = []
    if len(conflicts):
        question = int(conflicts[0]) if active else draw
        answer = ask(question)
        log = [question,answer]
        hit = np.flatnonzero(values[:,question]==answer)
        if len(hit)==1:
            choice = int(hit[0])
    return dict(log=log,choice=choice,errors=errors.tolist(),conflicts=len(conflicts))


def compare(model,gates,inputs,labels,menu,draw,ask):
    choices = model['selected']
    pair = [choices[k] for k in ('balanced','repair')]
    policies = {name:select(pair,gates,inputs,labels,menu,draw,ask,name==MAIN)
                for name in (MAIN,'random')}
    selected = {name:pair[path['choice']] for name,path in policies.items()}
    selected['quiet'] = pair[int(np.argmin(policies[MAIN]['errors']))]
    for name in ('balanced','repair','direct'):
        selected[name] = choices[name]
    return dict(source=model,policies=policies,selected=selected)


def oracle(layout,menu):
    def ask(question):
        row = menu[question]
        op,a,b = row[-3:]
        return int(row[layout[b if row[layout[op]] else a]])
    return ask


def diagnostic(gates):
    parent = ROOT.parent/'softassign_1386/results'
    assert digest(parent/'fit.json')==read(parent/'records.json')['fit.json']
    record = read(parent/'fit.json')['records'][9]
    tables,x,y = previous(9)
    menu,draw = pool(9)
    return {side:compare(record['updates'][side],gates,x,y[k],menu,draw,oracle(tables[k],menu))
            for k,side in ((1,'fact'),(3,'both'))}


def train():
    bank,gates = archive()
    records = []
    for index in range(24):
        layouts,inputs,labels = episode(index)
        menu,draw = pool(index)
        updates = {}
        for k,side in enumerate(SIDES):
            model = update(np.array(bank),gates,inputs,labels[k])
            updates[side] = compare(model,gates,inputs,labels[k],menu,draw,oracle(layouts[k],menu))
        records.append(dict(inputs=inputs.tolist(),answers=labels.tolist(),updates=updates,draw=draw))
    return dict(bank=bank,gates=gates.tolist(),records=records,diagnostic=diagnostic(gates))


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
