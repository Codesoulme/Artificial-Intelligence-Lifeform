"""Audit structural decoding without giving the reader world labels."""
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from switch_1434.study import (SEEDS,ARMS,process,ask,read,encode,materials,answers,canonical,masks,LANES)

BASE = ('last','mean','gate')
PERMS = np.array(list(itertools.permutations(range(4))))
HOT = np.eye(4)[PERMS].reshape(24,16)


def ordered(address,slots):
    a,b,c = slots
    local = np.asarray(address)[LANES[:,None],a]
    order = np.stack([c,b],1)
    return np.take_along_axis(local,order[:,None],axis=3)


def run(seed,proc,source,routes):
    doc = read(source/f'{seed}.json.gz')
    model = read(ROOT/'stateonly_1420/results/fit.json')['models'][doc['weights']]
    packets,truth,code,fresh,x,_ = materials(seed)
    affected = np.array(doc['affected'])
    shift = truth.copy()
    shift[LANES,affected,:4] = (shift[LANES,affected,:4]+1)%4
    assert ask(proc,dict(public=model,packet=packets[1])) is True
    world = {}
    trace = []
    for j,key in enumerate(ARMS):
        table = truth if j<3 else shift
        target = table.reshape(16,4,2,4)
        assert (np.sort(target,axis=-1)==np.arange(4)).all()
        goal = answers(table,np.tile(fresh,(2,1,1)),x)
        a,b = [s[j] for s in doc['record']['states']]
        assert a['names']==b['names']
        slots = np.array([[[tab[h].index(name) for name in labels[h][:4]] for h in range(3)]
                          for tab,labels in zip(b['names'],code,strict=True)]).transpose(1,0,2)
        info = routes[str(seed)][key]
        use = np.asarray(info['gate'])
        flags = np.zeros_like(use)
        flags[LANES[:,None],slots[0]] = use
        result = ask(proc,dict(old=a,last=b,use_last=flags.tolist()))
        older,last = [canonical(s,code,model['bank']) for s in (a,b)]
        avg = (older+last)*.5
        gate = np.where(use[:,:,None,None,None],last,avg)
        rows = {}
        details = {}
        for method,score in zip(BASE,(last,avg,gate),strict=True):
            # Check every feasible assignment by inner product with indicator matrices.
            values = score.reshape(16,4,2,16)@HOT.T
            sort = np.sort(values,axis=-1)
            ties = int((sort[...,-1]-sort[...,-2]<1.e-10).sum())
            for name in (method,method+'_one'):
                constrained = name!=method
                rec = result[name]
                addr = ordered(rec['address'],slots)
                coll = (np.diff(np.sort(addr,axis=-1),axis=-1)==0).any(-1)
                if constrained:
                    assert not coll.any()
                    actual = np.take_along_axis(score,addr[...,None],axis=-1).sum(-2).squeeze(-1)
                    assert np.max(np.abs(values.max(-1)-actual))<1.e-10
                else:
                    assert np.array_equal(score.argmax(-1),addr)
                good,mask = masks(addr,target)
                pred = answers(addr.reshape(16,4,8),np.tile(fresh,(2,1,1)),x)
                assert pred.tolist()==rec['pred']
                same = pred==goal
                both = same[:192]&same[192:]
                assert np.array_equal(both.sum(0),mask.sum((1,2,3)))
                focus = int(mask[LANES,affected].sum())
                assert focus==both[fresh[:,:,0]==affected].sum()
                row = dict(pairs=int(mask.sum()),focus=focus,rest=int(mask.sum()-focus),
                           bad=int((~good).sum()),collisions=int(coll.sum()),
                           wrong_permutations=int((~coll&~good.all(-1)).sum()),
                           digest=hashlib.sha256(encode(rec['pred'])).hexdigest())
                if not constrained:
                    prior = mask
                    ref = info['scores']['gate'] if name=='gate' else doc['scores'][key][name]
                    for metric in ('pairs','focus','rest','bad','digest'):
                        assert row[metric]==ref[metric]
                else:
                    row.update(gained=int((mask&~prior).sum()),lost=int((prior&~mask).sum()),near=ties)
                rows[name] = row
                details[name] = (addr,mask.sum((2,3)))
        if key=='stable_iid':
            for i,r in np.argwhere(details['gate'][1]!=details['last'][1]):
                trace.append(dict(lane=int(i),room=int(r),expected=target[i,r].tolist(),
                                  visits=info['visits'][i][r],agree=info['agree'][i][r],use_last=bool(use[i,r]),
                                  methods={k:dict(addr=v[i,r].tolist(),pairs=int(p[i,r]))
                                           for k,(v,p) in details.items()}))
        world[key] = rows
    return dict(scores=world,stable_iid_differences=trace)


def summarize(worlds):
    decisions,totals = {},{}
    for key in ARMS:
        group = [d['scores'][key] for d in worlds.values()]
        totals[key] = {name:{k:sum(row[name][k] for row in group) for k in fields if k!='digest'}
                       for name,fields in group[0].items()}
    for base in BASE:
        alt = base+'_one'
        checks = dict(each=all(r[base]['pairs']<=r[alt]['pairs'] for d in worlds.values() for r in d['scores'].values()),
                      segments=all(t[base][k]<=t[alt][k] for key,t in totals.items() if key.startswith('shift')
                                   for k in ('focus','rest')),
                      gain=sum(t[alt]['pairs']-t[base]['pairs'] for t in totals.values())>0)
        decisions[alt] = dict(checks=checks,keep=all(checks.values()))
    passed = [k for k,v in decisions.items() if v['keep']]
    dominant = [k for k in passed if all(t[k]['pairs']>=t[other]['pairs'] for t in totals.values() for other in passed)]
    return dict(totals=totals,decisions=decisions,dominant=dominant,worlds=worlds)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    source,gates,dest = map(Path,sys.argv[1:])
    routes = read(gates/'routes.json.gz')['worlds']
    with process(HERE/'reader.py') as proc:
        results = {str(seed):run(seed,proc,source,routes) for seed in SEEDS}
        proc.stdin.close()
        assert proc.wait(timeout=10)==0
    v = summarize(results)
    dest.mkdir(exist_ok=True)
    out = dest/'scores.json.gz'
    data = gzip.compress(encode(v),mtime=0)
    if not out.exists():
        out.write_bytes(data)
    assert out.read_bytes()==data
    print(v['decisions'])
