"""Rebuild historical errors, answer from leaves upward and check every challenge schedule."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from train import ROOT,read
from softassign_1386.audit import source

LIMITS = (3,6,9,12,18,24,63)
POLICIES = ('flat','deep','random')


def materials(seed):
    folder = ROOT.parent/'absentmap_1392/results'
    panels = read(folder/'fit.json')['panels'][str(seed)]
    output = read(folder/f'{seed}.json.gz')['output']
    old = read(ROOT.parent/'askstate_1389/results/fit.json')['records']
    models = read(ROOT.parent/'softbind_1384/results/fit.json')['records']
    for j,stream in enumerate(panels):
        tables = stream['tables']
        for i,target in enumerate(tables):
            rest = tables[:i]+tables[i+1:]
            if all(any(row[pos]==target[pos] for row in rest) for pos in range(12,24)):
                continue
            entry = output[j][i]['expand']
            pick = entry['paths']['missing'][0][3]
            assert pick>=0
            proposal = entry['options'][pick]
            assert proposal!=target and proposal[:12]==target[:12]
            idx = old[j]['index']
            yield dict(stream=j,within=i,proposal=proposal),target,idx,source(idx%12,models)


def panels(seed,case,idx,positions,target):
    proposal = case['proposal']
    bank = [proposal]
    for a in range(12,24):
        for b in range(a+1,24):
            alt = proposal.copy()
            alt[a],alt[b] = alt[b],alt[a]
            bank.append(alt)
    bank.append(target)
    rng = np.random.default_rng(10019300+seed+100*case['stream']+case['within'])
    raw = rng.integers(0,4,(256,24))
    raw[:,12:] &= 1
    for i in range(256):
        while raw[i,1]==idx%4:
            raw[i,1] = rng.integers(0,4)
    physical = raw[:,np.argsort(positions)]
    rows = np.arange(256)[:,None]
    for name,size in [('flat',2),('deep',128)]:
        ops = 12+rng.integers(12,size=(256,size-1))
        leaves = rng.integers(12,size=(256,size))
        out = []
        for table in bank:
            memory = physical[:,table]
            values = memory[rows,leaves]
            width = size//2
            while width:
                gate = memory[rows,ops[:,width-1:width*2-1]]
                values = np.where(gate,values[:,1::2],values[:,::2])
                width //= 2
            out.append(values[:,0])
        yield name,np.array(out)


def rank(bank,ordered):
    active = np.ones(256,bool)
    needed = np.full(66,3)
    result = []
    while needed.max()>0 and len(result)<63:
        differs = bank[1:67][needed>0]!=bank[0]
        scores = differs.sum(axis=0)
        eligible = np.flatnonzero(active)
        index = eligible[0] if ordered else eligible[np.argmax(scores[eligible])]
        result.append(int(index))
        active[index] = False
        needed -= (bank[1:67,index]!=bank[0,index]).astype(int)
    return result


def enumerate_changes(bank,pos):
    n = bank.shape[1]
    edited = np.tile(bank[pos],(3*n+1,1))
    for col,val in enumerate(bank[pos]):
        edited[1+3*col:4+3*col,col] = sorted(set(range(4))-{int(val)})
    missed = np.count_nonzero(edited!=bank[0],axis=1)
    denied = missed>1
    eligible = edited[~denied]
    accepts = np.ones(len(eligible),bool)
    for alt in bank[1:67]:
        accepts &= np.count_nonzero(eligible!=alt,axis=1)>1
    return int(accepts.sum()),int(denied.sum()),int(not denied[0] and accepts[0]),int(denied[0])


def verify(bank,two):
    n = bank.shape[1]
    trials = 1+3*n
    good,false_alarm,clean,_ = enumerate_changes(bank,0)
    mis,rejected,_,clean_reject = enumerate_changes(bank,-1)
    # For a true swap its own row is compatible under every substitution.
    unequal = bank[1:67]!=bank[0]
    before = unequal.sum(1)
    count = (before>1).astype(int)
    for col in range(n):
        for delta in (1,2,3):
            values = (bank[1:67,col]+delta)%4
            count += before-unequal[:,col]+(values!=bank[0,col])>1
    robust = int(rejected==trials)
    return dict(asked=n,nominal=int(good==trials),clean_nominal=clean,
                swaps=int(sum(count==trials)),clean_swaps=int(sum(before>=2)),
                historical=robust,clean_history=clean_reject,false_alarms=false_alarm,
                false_accepts=mis,wrong_cases=rejected,nominal_cases=good,swap_cases=int(count.sum()),
                trials=trials,two=int(two),two_rejected=int(two)*robust)


def audit(root):
    fit = read(root/'fit.json')
    expected,score,checks = {},{},{}
    for seed in (282000,283000):
        key = str(seed)
        batch = read(root/f'{seed}.json.gz')
        items = list(materials(seed))
        assert len(items)==len(batch['results'])==23 and batch['seed']==seed
        assert [x[0] for x in items]==fit['batches'][key]
        totals = {f'{p}/{n}':Counter() for p in POLICIES for n in LIMITS}
        for i,(case,target,idx,positions) in enumerate(items):
            stored = batch['results'][i]
            two = sum(a!=b for a,b in zip(case['proposal'],target,strict=True))==2
            for name,bank in panels(seed,case,idx,positions,target):
                assert bank[:-1].tolist()==stored['answers'][name]
                for policy in (('deep','random') if name=='deep' else ('flat',)):
                    order = rank(bank,policy=='random')
                    assert order==stored['order'][policy]
                    for limit in LIMITS:
                        row = verify(bank[:,order[:limit]],two)
                        expected[f'{seed}/{i}/{policy}/{limit}'] = row
                        totals[f'{policy}/{limit}'].update(row)
        score[key] = totals
        z = totals['deep/9']
        checks[key] = dict(safe=not z['false_alarms'] and not z['false_accepts'],
            confirmed=z['nominal']>=21,rejected=z['historical']>=21,swaps=20*z['swaps']>=19*1518,
            advantage=all(z[k]>max(totals['random/9'][k],totals['flat/9'][k]) for k in ('nominal','swaps')))
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=score,checks=checks,keep=all(all(r.values()) for r in checks.values()))
    print('Verified each historical mistake, every tree and every allowed substitution.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
