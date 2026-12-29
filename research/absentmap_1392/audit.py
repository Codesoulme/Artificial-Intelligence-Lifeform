"""Construct all worlds and counterfactual schedules independently of the learner."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from train import ROOT,read
from askstate_1389.audit import materials
from opmatch_1388.audit import alternatives
from earlyask_1391.audit import choose,confirm,checker

METHODS = ('expand','closed')
KINDS = ('clean','feedback','storage','review')


def questions(seed,j,layout,index):
    rng = np.random.default_rng(seed+j)
    data = []
    for _ in range(256):
        logical = rng.integers(4,size=24)
        logical[12:] &= 1
        while logical[1]==index%4:
            logical[1] = rng.integers(4)
        op = 12+int(rng.integers(0,12))
        a,b = rng.permutation(12)[:2]
        data.append((logical[np.argsort(layout)].tolist(),op,int(a),int(b)))
    return data


def forecasts(items,tables):
    return np.array([[r[t[b if r[t[op]] else a]] for t in tables] for r,op,a,b in items])


def exercise(i):
    name = 0 if not i else 1 if i<19 else 2 if i<37 else 3
    t,d = divmod(i-(0,1,19,37)[name],3)
    return KINDS[name],t,d+1


def replay(matrix,truth,kind,t,inc):
    used,values = [],[]
    errors = np.zeros(matrix.shape[1],int)
    for pos in range(6):
        q = choose(matrix,errors,used,True,9-pos)
        y = int(truth[q])
        if kind=='feedback' and pos==t:
            y = (y+inc)%4
        errors += matrix[q]!=y
        used.append(q)
        values.append(y)
    if kind=='storage':
        values[t] = (values[t]+inc)%4
    return values,used


def verify_group(j,records,tables,panels,seed,rows,summary):
    assert len(records)==len(tables)
    paths = {}
    for removed,entry in enumerate(records):
        visible = [r for k,r in enumerate(tables) if k!=removed]
        edges = [sorted(set(z)) for z in zip(*(v[12:] for v in visible))]
        all_tables = sorted([visible[0][:12]+suffix for suffix in alternatives(edges)])
        eligible = tables[removed] in all_tables
        for name in METHODS:
            options = all_tables if name=='expand' else sorted(visible)
            assert entry[name]['options']==options
            first = forecasts(panels[0],options)
            second = forecasts(panels[1],options)
            _,invert = checker(j,first,'robust')
            for side,k in (('kept',(removed-1)%len(tables)),('missing',removed)):
                target = tables[k]
                reachable = all(target[pos] in [row[pos] for num,row in enumerate(tables) if num!=k]
                                for pos in range(12,24))
                if side=='missing':
                    assert reachable==eligible
                category = 'kept' if side=='kept' else ('recoverable' if reachable else 'outside')
                initial_truth = forecasts(panels[0],[target])[:,0]
                extended = np.column_stack([second,forecasts(panels[1],[target])])
                trials = entry[name]['paths'][side]
                assert len(trials)==46
                events = []
                for num,outcome in enumerate(trials):
                    kind,t,inc = exercise(num)
                    word,used = replay(first,initial_truth,kind,t,inc)
                    errors = invert(tuple(word))
                    count = int((errors<=1).sum())
                    pick,log = confirm(extended,np.r_[errors,10],len(options),kind,t,inc)
                    if pick==-1 and (log[-1][2] if log else count)>1:
                        pick = -2
                    assert outcome==[word,used,count,pick,log]
                    decision = ('unresolved' if pick==-2 else 'unknown' if pick<0 else
                                'correct' if options[pick]==target else 'wrong')
                    events.append(decision)
                    old = pick>=0 and options[pick] in visible
                    fired = int(kind in ('feedback','storage') or (kind=='review' and t<len(log)))
                    row = rows.setdefault(f'{seed}/{j}/{k}/{name}/{side}/{kind}',Counter())
                    for value in (row,summary[name][category]):
                        value.update(total=1,correct=0,wrong=0,unknown=0,unresolved=0,
                                     false_old=int(old and decision=='wrong'),new=int(pick>=0 and not old),
                                     possible=int(reachable),extra=len(log),triggered=fired)
                        value[decision] += 1
                paths[k,name,side] = events
    for idx in range(len(tables)):
        for method in METHODS:
            paired = Counter(a+'-'+b for a,b in zip(paths[idx,method,'kept'],paths[idx,method,'missing'],strict=True))
            rows[f'{seed}/{j}/{idx}/{method}/paired'] = paired
            summary[method]['paired'].update(paired)


def audit(root):
    cases = list(materials(read(ROOT.parent/'askstate_1389/results/fit.json')))[:6]
    fit = read(root/'fit.json')
    rows,groups,checks = {},{},{}
    for seed in (282000,283000):
        data = read(root/f'{seed}.json.gz')
        assert data['seed']==seed and len(data['output'])==6
        totals = {m:{k:Counter() for k in ('recoverable','outside','kept','paired')} for m in METHODS}
        for j,(layout,_,_,_,tables,index) in enumerate(cases):
            q1,q2 = [questions(start+seed,j,layout,index) for start in (9919200,9929200)]
            tokens = [[item[1]-12 for item in panel] for panel in (q1,q2)]
            assert fit['panels'][str(seed)][j]==dict(tables=tables,tokens=tokens,
                first=forecasts(q1,tables).T.tolist(),second=forecasts(q2,tables).T.tolist())
            verify_group(j,data['output'][j],tables,(q1,q2),seed,rows,totals)
        groups[str(seed)] = totals
        present,possible,unknown = [totals['expand'][s] for s in ('kept','recoverable','outside')]
        assert present['total']==possible['total']+unknown['total']==71*46
        mistakes = possible['wrong']+unknown['wrong']
        checks[str(seed)] = dict(safe=present['wrong']+mistakes==0,kept=present['correct']*20>=19*present['total'],
            recovered=possible['correct']*20>=19*possible['total'],outside=unknown['unknown']*10>=9*unknown['total'],
            gain=mistakes<totals['closed']['recoverable']['wrong']+totals['closed']['outside']['wrong'])
    assert read(root/'decisions.json.gz')==rows
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified all paired removals, query choices, reconstructions and unknowns.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
