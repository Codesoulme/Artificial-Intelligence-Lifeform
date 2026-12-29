"""Rebuild historical errors, answer from leaves upward and check every challenge schedule."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from train import ROOT,read
from softassign_1386.audit import source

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


def schedules(bank,search):
    delta = (bank[1:67]!=bank[:1]).astype(np.int32)
    best = 199
    attempts = changes = 0
    for start in range(-1,16 if search else 0):
        attempts += 1
        picks = []
        for step in range(9):
            needed = delta[:,picks].sum(1)<3
            ranks = delta[needed].sum(0)
            ranks[picks] = -1
            picks.append(start if step==0 and start>=0 else int(np.argmax(ranks)))
        deficit = np.maximum(0,3-delta[:,picks].sum(1)).sum()
        for _ in range(9 if search else 0):
            if deficit==0:
                break
            top = (deficit,-1,-1)
            for slot in range(9):
                missing = 3-delta[:,picks[:slot]+picks[slot+1:]].sum(1)
                losses = np.maximum(0,missing[:,None]-delta).sum(0)
                losses[picks] = deficit
                new = int(losses.argmin())
                top = min(top,(losses[new],slot,new))
            if top[1]<0:
                break
            changes += 1
            deficit = top[0]
            picks[top[1]] = top[2]
        if deficit<best:
            best,order = int(deficit),picks
        if not best:
            break
    return dict(loss=best,order=order,attempts=attempts,changes=changes,answers=bank[:67,order].tolist())


def rebuild(seed,case,idx,positions,target):
    proposal = case['proposal']
    assert target[:12]==proposal[:12] and sorted(proposal)==sorted(target)==list(range(24))
    bank = [proposal]
    for a in range(12,24):
        for b in range(a+1,24):
            alt = proposal.copy()
            alt[a],alt[b] = alt[b],alt[a]
            bank.append(alt)
    bank.append(target)
    for a in range(12,24):
        for b in range(a+1,24):
            for c in range(b+1,24):
                for sign in [1,-1]:
                    alt = proposal.copy()
                    ring = [a,b,c]
                    for m,item in enumerate(ring):
                        alt[item] = proposal[ring[(m+sign)%3]]
                    bank.append(alt)
    for a in range(12):
        for b in range(a+1,12):
            alt = proposal.copy()
            alt[a],alt[b] = alt[b],alt[a]
            bank.append(alt)
    assert len(bank)==574
    rng = np.random.default_rng(10019300+seed+100*case['stream']+case['within'])
    raw = rng.integers(0,4,(256,24))
    raw[:,12:] &= 1
    for i in range(256):
        while raw[i,1]==idx%4:
            raw[i,1] = rng.integers(0,4)
    physical = raw[:,np.argsort(positions)]
    rng.integers(12,size=(256,1))
    rng.integers(12,size=(256,2))
    ops = 12+rng.integers(12,size=(256,127))
    leaves = rng.integers(12,size=(256,128))
    ref = physical[:,proposal]
    assert np.all(ref[:,12:]<2)
    table = np.array(bank)

    def natural(ids,which):
        values = physical[ids][:,table[:which]]
        q = np.arange(len(ids))[:,None,None]
        bidx = np.arange(which)[None,:,None]
        out = values[q,bidx,leaves[ids,None,:]]
        for width in [64,32,16,8,4,2,1]:
            gates = values[q,bidx,ops[ids,None,width-1:2*width-1]]
            out = np.where(gates,out[:,:,1::2],out[:,:,::2])
        return out[:,:,0].T

    def path(ids,which):
        values = physical[ids][:,table[:which]]
        result = []
        for q,row in zip(ids,values,strict=True):
            major = int(sum(row[0,12:])>=6)
            minor = np.flatnonzero(row[0,12:]!=major)+12
            rest = np.flatnonzero(row[0,12:]==major)+12
            test = np.r_[minor,rest][:7]
            agrees = np.all(row[:,test]==row[0,test],axis=1)
            a = q%12
            diff = np.flatnonzero(np.roll(row[0,:12],-a)!=row[0,a])
            b = (a+diff[0])%12 if len(diff) else a
            if len(diff):
                assert np.array_equal(agrees,np.all(row[:,12:]==row[0,12:],axis=1))
            result.append(np.where(agrees,row[:,a],row[:,b]))
        return np.array(result).T

    for tag,fn in [('deep',natural),('path',path)]:
        pred = fn(np.arange(256),67)
        for search in (False,True):
            record = schedules(pred,search)
            yield tag+('_search' if search else ''),record,fn(record['order'],574)


def check(y):
    # Enumerate unique response vectors, then classify all originating cases.
    edits = [y]
    for q in range(9):
        for inc in (3,2,1):
            z = y.copy()
            z[:,q] = (z[:,q]+inc)%4
            edits.append(z)
    data,ix = np.unique(np.concatenate(edits),axis=0,return_inverse=True)
    reject = np.count_nonzero(data!=y[0],axis=1)>=2
    allow = ~reject
    for other in y[1:67]:
        allow &= np.count_nonzero(data!=other,axis=1)>=2
    wrong = allow[ix].reshape(28,-1)
    denied = reject[ix].reshape(28,-1)
    result = dict(nominal=int(all(wrong[:,0])),clean_nominal=int(wrong[0,0]),
        accepts=int(wrong[:,0].sum()),alarms=int(denied[:,0].sum()))
    for group,lo,hi in [('swap',1,67),('history',67,68),('cycle',68,508),('fact',508,574)]:
        no,yes = denied[:,lo:hi],wrong[:,lo:hi]
        result[group] = int(sum(no.sum(0)==28))
        result[group+'_clean'] = int(no[0].sum())
        result[group+'_wrong'] = int(yes.sum())
        result[group+'_wrong_clean'] = int(yes[0].sum())
        result[group+'_unresolved'] = int(no.size-yes.sum()-no.sum())
    return result


def audit(root):
    fit = read(root/'fit.json')
    expected,score,checks = {},{},{}
    for seed in (282000,283000):
        key = str(seed)
        batch = read(root/f'{seed}.json.gz')
        items = list(materials(seed))
        assert len(items)==len(batch['results'])==23 and batch['seed']==seed
        assert [x[0] for x in items]==fit['batches'][key]
        totals = {}
        for i,(case,target,idx,positions) in enumerate(items):
            stored = batch['results'][i]
            assert len(stored)==4
            for method,record,answers in rebuild(seed,case,idx,positions,target):
                assert stored[method]==record
                row = check(answers)
                for field in ('loss','changes','attempts'):
                    row[field] = record[field]
                expected[f'{seed}/{i}/{method}'] = row
                totals.setdefault(method,Counter()).update(row)
        score[key] = totals
        z = totals['path_search']
        checks[key] = dict(safe=not sum(z[k] for k in ('alarms','swap_wrong','history_wrong','cycle_wrong')),
            confirmed=z['nominal']==23,rejected=z['history']==23,swaps=z['swap']==1518,
            cycles=z['cycle']==10120,advantage=z['nominal']>totals['deep_search']['nominal'])
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=score,checks=checks,keep=all(all(r.values()) for r in checks.values()))
    print('Verified both question designs, schedules and fault cases.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
