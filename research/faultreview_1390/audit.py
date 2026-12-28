"""Verify both fault channels and every decision using transcript compatibility."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from train import ROOT,read
from askstate_1389.audit import materials

MODES = ('joint','silent','random','early','late','legacy')
KINDS = ('clean','feedback','storage','review','original','edited')


def question(votes,active):
    if len(active)<2:
        return None
    scores = [sum(n*n for n in Counter(col).values()) for col in zip(*(votes[k] for k in active))]
    return scores.index(min(scores)) if min(scores)<len(active)**2 else None


def unfold(j,votes,world,substitution=None):
    active = list(range(len(votes)))
    word = [(j+t)%4 for t in range(6)]
    length = 0
    for t in range(6):
        q = question(votes,active)
        if q is None:
            break
        y = votes[world][q]
        if substitution and substitution[0]==t:
            y = (y+substitution[1])%4
        word[t] = y
        length += 1
        active = [k for k in active if votes[k][q]==y]
    return word,length


def scenarios(j,votes):
    base = []
    events = []
    for k in range(len(votes)):
        word,n = unfold(j,votes,k)
        base.append(word)
        events.append([k,'clean',-1,0,word])
        for pos in range(6):
            for increment in range(1,4):
                if pos<n:
                    early = unfold(j,votes,k,(pos,increment))[0]
                    events.append([k,'feedback',pos,increment,early])
                late = word.copy()
                late[pos] = (word[pos]+increment)%4
                events.append([k,'storage',pos,increment,late])
                if pos<3:
                    events.append([k,'review',pos,increment,word])
    return base,events


def compat(j,word,votes,base):
    active = list(range(len(votes)))
    errors = [0]*len(votes)
    for t,value in enumerate(word):
        q = question(votes,active)
        if q is None:
            if value!=(j+t)%4:
                errors = [9]*len(votes)
            continue
        active = [i for i in active if votes[i][q]==value]
        for k,row in enumerate(votes):
            errors[k] += int(row[q]!=value)
    flags = []
    for k,expected in enumerate(base):
        differing = sum(a!=b for a,b in zip(expected,word,strict=True))
        flags.append(int(differing==0)+2*int(errors[k]==1)+4*int(differing==1))
    return flags,active[0] if len(active)==1 else -1


def new_panel(seed,j,layout,tables,index):
    rng = np.random.default_rng(9719000+seed+j)
    result = []
    for _ in range(256):
        values = rng.integers(4,size=24)
        values[12:] &= 1
        while values[1]==index%4:
            values[1] = rng.integers(0,4)
        memory = values[np.argsort(layout)].tolist()
        op = 12+int(rng.integers(12))
        a,b = rng.permutation(12)[:2]
        result.append([memory[row[b if memory[row[op]] else a]] for row in tables])
    return np.array(result)


def verify(method,observed,support,legacy,panel,world,kind,turn,increment):
    if method=='legacy':
        assert observed==[legacy,[]]
        return
    eligible = {'early':3,'late':5}.get(method,7)
    remaining = {k:int(not flag&1) for k,flag in enumerate(support) if flag&eligible}
    trace = []
    for t in range(3):
        if len(remaining)<=1 or method=='silent':
            break
        if method=='random':
            q = t
        else:
            masses = np.zeros((256,4),dtype=np.int64)
            for k,used in remaining.items():
                if not used:
                    masses += 1
                masses[np.arange(256),panel[:,k]] += 1 if used else 3*(2-t)
            rank = (masses**2).sum(1)
            for past in trace:
                rank[past[0]] = 10**12
            q = int(rank.argmin())
        y = int(panel[q,world])
        if kind=='review' and t==turn:
            y = (y+increment)%4
        remaining = {k:n+int(panel[q,k]!=y) for k,n in remaining.items() if n+int(panel[q,k]!=y)<=1}
        trace.append([q,y,len(remaining)])
    expected = next(iter(remaining)) if len(remaining)==1 else -1
    assert observed==[expected,trace]


def extract(step,j):
    return [max(range(4),key=lambda i:sum(head[i] for head in entry))
            for entry in step['reads'][j]['score'][:6]]


def audit(root):
    directory = ROOT.parent/'askstate_1389/results'
    prior = read(directory/'fit.json')
    fit = read(root/'fit.json')
    assert [s['source'] for s in fit['streams']]==prior['records']
    rows,groups,checks = {},{},{}
    scenarios_by_stream = []
    for j,case in enumerate(materials(prior)):
        layout,target,_,votes,tables,index = case
        base,events = scenarios(j,votes)
        assert events==fit['streams'][j]['trials']
        options = {tuple(r[4]) for r in events}
        catalog = {w:compat(j,w,votes,base) for w in options}
        expected = {''.join(map(str,w)):v[0] for w,v in catalog.items()}
        assert expected==fit['streams'][j]['support']
        truth = tables.index(target) if target in tables else -1
        scenarios_by_stream.append((layout,tables,index,truth,events,catalog,base,votes))
    for seed in (282000,283000):
        old = read(directory/f'{seed}.json.gz')
        data = read(root/f'{seed}.json.gz')
        assert data['seed']==seed and len(data['results'])==8
        metrics = {kind:{name:Counter() for name in MODES} for kind in KINDS}
        for j,(layout,tables,index,truth,events,catalog,base,votes) in enumerate(scenarios_by_stream):
            panel = new_panel(seed,j,layout,tables,index)
            tests = events+[[truth,'original',-1,0,extract(old['steps'][-1],j)],
                            [truth,'edited',-1,0,extract(old['branch'],j)]]
            for event,answers in zip(tests,data['results'][j],strict=True):
                world,kind,turn,increment,word = event
                token = tuple(word)
                if token not in catalog:
                    catalog[token] = compat(j,token,votes,base)
                    assert not any(catalog[token][0])
                flags,old_choice = catalog[token]
                assert set(answers)==set(MODES)
                for mode,observed in answers.items():
                    verify(mode,observed,flags,old_choice,panel,world,kind,turn,increment)
                    picked,log = observed
                    outcome = 'abstain' if picked<0 else 'correct' if picked==world else 'wrong'
                    changed = kind in ('feedback','storage') or (kind=='review' and turn<len(log))
                    for totals in (metrics[kind][mode],rows.setdefault(f'{seed}/{j}/{kind}/{mode}',Counter())):
                        totals.update(total=1,questions=len(log),triggered=int(changed),correct=0,wrong=0,abstain=0)
                        totals[outcome] += 1
        groups[str(seed)] = metrics
        z = {k:v['joint'] for k,v in metrics.items()}
        checks[str(seed)] = dict(safe=sum(x['wrong'] for x in z.values())==0,
            clean=z['clean']['correct']*20>=19*z['clean']['total'],
            faults=all(z[k]['correct']*5>=4*z[k]['total'] for k in ('storage','feedback','review')),
            gain=all(z[k]['correct']>metrics[k][m]['correct'] for k in ('storage','feedback') for m in ('silent','random')),
            archives=z['original']['correct']==6 and z['original']['abstain']==2 and z['edited']['correct']>=5)
    assert rows==read(root/'decisions.json.gz')
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(r.values()) for r in checks.values()))
    print('Verified causal histories, saved states and every review decision.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
