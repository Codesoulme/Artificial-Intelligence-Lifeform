"""Reconstruct the visible trace and check it against each world instead of generating a lookup table."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from train import ROOT,read
from faultreview_1390.audit import new_panel
from askstate_1389.audit import materials

NAMES = ('robust','stop','extend','random')
CATEGORIES = ('clean','feedback','storage','review')


def choose(bank,errors,used,tolerate,left):
    # A clean hypothesis can also account for one unexpected reply.
    mass = np.zeros((256,4),int)
    for i,h in enumerate(errors):
        if h==0:
            if tolerate:
                mass += 1
            mass[np.arange(256),bank[:,i]] += 3*(left-1) if tolerate else 1
        elif tolerate and h==1:
            mass[np.arange(256),bank[:,i]] += 1
    costs = (mass*mass).sum(axis=1)
    costs[used] = 10**12
    q = int(np.argmin(costs))
    if not tolerate and costs[q]==int((errors==0).sum())**2:
        return None
    return q


def checker(j,bank,method):
    n = bank.shape[1]

    @lru_cache(maxsize=None)
    def walk(prefix):
        if not prefix:
            return np.zeros(n,int),(),True
        last = prefix[-1]
        before = prefix[:-1]
        errors,history,valid = walk(before)
        q = prompt(before)
        if q is None:
            return errors,history,valid and last==(j+len(before))%4
        return errors+(bank[q]!=last),history+(q,),valid

    @lru_cache(maxsize=None)
    def prompt(prefix):
        errors,history,_ = walk(prefix)
        if method=='random':
            return len(history)
        q = choose(bank,errors,list(history),method=='robust',9-len(prefix))
        if q is None and method=='extend':
            q = min(set(range(256))-set(history))
        return q

    def expected(k,category,t,inc):
        word = []
        for pos in range(6):
            q = prompt(tuple(word))
            if q is None:
                val = (pos+j)%4
            else:
                val = int(bank[q,k])
                if category=='feedback' and pos==t:
                    val = (val+inc)%4
            word.append(val)
        history = list(walk(tuple(word))[1])
        if category=='storage':
            word[t] = (word[t]+inc)%4
        return word,history

    clean = np.array([expected(i,'clean',-1,0)[0] for i in range(n)])

    @lru_cache(maxsize=None)
    def invert(word):
        errors,_,padding_ok = walk(word)
        late = np.count_nonzero(clean!=word,axis=1)
        return np.minimum(errors,late) if padding_ok else late
    return expected,invert


def confirm(matrix,potential,k,kind,t,increment):
    failures = potential.copy()
    log = []
    while (failures<=1).sum()>1 and len(log)<3:
        q = choose(matrix,failures,[v[0] for v in log],True,3-len(log))
        y = int(matrix[q,k])
        if kind=='review' and len(log)==t:
            y = (y+increment)%4
        failures += matrix[q]!=y
        log.append([q,y,int((failures<=1).sum())])
    feasible = np.flatnonzero(failures<=1)
    return int(feasible[0]) if len(feasible)==1 else -1,log


def audit(root):
    old = read(ROOT.parent/'askstate_1389/results/fit.json')
    items = list(materials(old))[:6]
    fit = read(root/'fit.json')
    rows,groups,checks = {},{},{}
    for seed in (282000,283000):
        number = str(seed)
        data = read(root/f'{seed}.json.gz')
        assert data['seed']==seed and len(data['output'])==len(fit['panels'][number])==6
        z = {k:{m:Counter() for m in NAMES} for k in (*CATEGORIES,'paired')}
        for j,(layout,_,_,_,tables,index) in enumerate(items):
            a = new_panel(seed+100100,j,layout,tables,index)
            b = new_panel(seed+110100,j,layout,tables,index)
            assert fit['panels'][number][j]==dict(first=a.T.tolist(),second=b.T.tolist())
            records = data['output'][j]
            n = len(tables)
            assert set(records)==set(NAMES) and all(len(v)==46*n for v in records.values())
            for name in NAMES:
                expected,invert = checker(j,a,name)
                for i,entry in enumerate(records[name]):
                    world,r = divmod(i,46)
                    category = 0 if not r else 1 if r<19 else 2 if r<37 else 3
                    kind = CATEGORIES[category]
                    t,inc = divmod(r-(0,1,19,37)[category],3)
                    word,past = expected(world,kind,t,inc+1)
                    errors = invert(tuple(word))
                    chosen,trace = confirm(b,errors,world,kind,t,inc+1)
                    size = int((errors<=1).sum())
                    assert entry==[word,past,size,chosen,trace]
                    assert len(past)+len(trace)<=9
                    triggered = int(category==2 or (category==1 and t<len(past)) or (category==3 and t<len(trace)))
                    tags = [kind]
                    if category==1 and len(records['stop'][i][1])>t:
                        tags.append('paired')
                    outcome = 'correct' if world==chosen else 'wrong' if chosen>=0 else 'abstain'
                    for family in tags:
                        for total in (z[family][name],rows.setdefault(f'{seed}/{j}/{family}/{name}',Counter())):
                            total.update(total=1,correct=0,wrong=0,abstain=0,asked=len(past),extra=len(trace),
                                         triggered=triggered,ambiguous=int(size>1))
                            total[outcome] += 1
        groups[number] = z
        main = {k:z[k]['robust'] for k in z}
        totals = {m:sum(z[k][m]['correct'] for k in CATEGORIES) for m in NAMES}
        checks[number] = dict(safe=not sum(v['wrong'] for v in main.values()),
            clean=20*main['clean']['correct']>=19*main['clean']['total'],
            errors=all(10*main[k]['correct']>=9*main[k]['total'] for k in CATEGORIES[1:]),
            early=main['paired']['correct']>z['paired']['stop']['correct'],
            full=main['feedback']['correct']>max(z['feedback'][m]['correct'] for m in ('extend','random')),
            total=totals['robust']>=max(totals['extend'],totals['random']))
    assert rows==read(root/'decisions.json.gz')
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Verified actual questions, inverse histories, fresh panels and matched-event scores.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
