"""Count feedback-compatible operator assignments before requesting one label."""
from functools import lru_cache
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from reader_1269.train import read, save, digest, SEEDS
from softassign_1386.train import original, archive, update, SIDES, predict
from onequery_1387.train import select,oracle,episode as previous,pool as previous_pool

MAIN = 'expanded'
MODES = (MAIN,'random','quiet','pair','balanced','repair','direct')


def episode(index):
    source = original(index%12)[1]
    rng = np.random.default_rng(9518800+index)
    size = 4 if index<12 else 6
    facts,ops = rng.permutation(12)[:size],rng.permutation(12)[:size]+12
    tables = np.tile(source,(4,1))
    for side in (1,3):
        tables[side,facts] = source[np.roll(facts,-1)]
    for side in (2,3):
        tables[side,ops] = source[np.roll(ops,-1)]
    rows = []
    for _ in range(5):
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
    rng = np.random.default_rng(9538800+index)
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


def allowed(facts,slots,rows,labels,gates):
    options = [set(slots) for _ in range(12)]
    for row,label in zip(rows,labels,strict=True):
        op,a,b = row[-3:]
        options[op-12] = {s for s in options[op-12] if row[facts[b if gates[row[s]] else a]]==label}
    return [sorted(o) for o in options]


def solve(edges,prior):
    @lru_cache(maxsize=None)
    def back(used):
        j = used.bit_count()
        if j==12:
            return 1,(0,())
        count,best = 0,None
        for slot in edges[j]:
            bit = 1<<slot
            if used&bit:
                continue
            paths,tail = back(used|bit)
            if paths:
                count += paths
                candidate = (int(slot!=prior[12+j])+tail[0],(slot,)+tail[1])
                if best is None or candidate<best:
                    best = candidate
        return count,best
    total,best = back(0)
    marginals = np.zeros((12,24),dtype=np.int64)
    prefix = {0:1}
    for j,opts in enumerate(edges):
        following = {}
        for used,mult in prefix.items():
            for s in opts:
                bit = 1<<s
                if not used&bit:
                    nxt = used|bit
                    ways = back(nxt)[0]
                    if ways:
                        marginals[j,s] += ways*mult
                        following[nxt] = following.get(nxt,0)+mult
        prefix = following
    assert (marginals.sum(1)==total).all()
    back.cache_clear()
    choice = prior.copy() if not total else prior[:12]+list(best[1])
    return total,choice,marginals


def refine(base,slots,gates,edges,menu,draw,ask,random):
    count,initial,masses = solve(edges,base)
    choice,remaining,log = initial,count,[]
    if count>1:
        op,left,right = menu[:,-3:].T
        rows = np.arange(len(menu))
        left_val = menu[rows,np.asarray(base)[left]]
        right_val = menu[rows,np.asarray(base)[right]]
        votes = np.where(gates[menu[:,:24]],right_val[:,None],left_val[:,None])
        mass = masses[op-12]
        bins = np.stack([((votes==value)*mass).sum(1) for value in range(4)])
        costs = (bins*bins).sum(0)
        if int(costs.min())<count*count:
            q = draw if random else int(costs.argmin())
            y = ask(q)
            log = [q,y]
            restricted = edges.copy()
            key = int(op[q])-12
            restricted[key] = [s for s in slots if s in edges[key] and votes[q,s]==y]
            remaining,choice,_ = solve(restricted,base)
    return dict(count=count,remaining=remaining,log=log,initial=initial,choice=choice)


def expand(model,gates,x,y,menu,draw,ask):
    picks = model['selected']
    pair = [picks['balanced'],picks['repair']]
    route = select(pair,gates,x,y,menu,draw,ask,True)
    base = pair[0]
    slots = sorted(picks['direct'][12:])
    edges = allowed(base,slots,x,y,gates)
    policies = {mode:refine(base,slots,gates,edges,menu,draw,ask,mode=='random')
                for mode in ('expanded','random')}
    selected = {m:picks[m] for m in ('balanced','direct','repair')}
    selected.update(pair=pair[route['choice']],quiet=policies[MAIN]['initial'])
    selected.update({m:p['choice'] for m,p in policies.items()})
    return dict(source=model,edges=edges,policies=policies,route=route,selected=selected)


def diagnostic(gates):
    directory = ROOT.parent/'onequery_1387/results'
    assert digest(directory/'fit.json')==read(directory/'records.json')['fit.json']
    previous_model = read(directory/'fit.json')['records'][23]['updates']['both']['source']
    tables,x,y = previous(23)
    menu,draw = previous_pool(23)
    result = expand(previous_model,gates,x,y[-1],menu,draw,oracle(tables[-1],menu))
    result['recovered'] = result['selected'][MAIN]==tables[-1].tolist()
    return result


def train():
    bank,gates = archive()
    replay = diagnostic(gates)
    records = []
    for index in range(24):
        layouts,inputs,labels = episode(index)
        menu,draw = pool(index)
        updates = {}
        for k,side in enumerate(SIDES):
            model = update(np.array(bank),gates,inputs,labels[k])
            updates[side] = expand(model,gates,inputs,labels[k],menu,draw,oracle(layouts[k],menu))
        records.append(dict(inputs=inputs.tolist(),answers=labels.tolist(),updates=updates,draw=draw))
    return dict(bank=bank,gates=gates.tolist(),records=records,diagnostic=replay)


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
