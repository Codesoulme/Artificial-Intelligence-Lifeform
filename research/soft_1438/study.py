"""Replay the T1437 evaluation with a third decoder."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from alias_1437.study import (SEEDS,ARMS,LANES,process,ask,materials,encode,read,ordered,masks,answers)
from prefix_1432.score import targets

OPTIONS = np.indices((4,4,4,4)).reshape(4,-1).T
INDICATORS = np.eye(4)[OPTIONS].reshape(-1,16)


def penalty(index):
    return np.log(3.)*(np.diff(np.sort(index,axis=-1),axis=-1)==0).sum(-1)


def audit(scores,addr):
    all_values = scores.reshape(16,4,2,16)@INDICATORS.T-penalty(OPTIONS)
    chosen = np.take_along_axis(scores,addr[...,None],-1).sum(-2).squeeze(-1)-penalty(addr)
    assert np.abs(all_values.max(-1)-chosen).max()<1.e-10
    opt = np.sort(all_values,axis=-1)
    return int((opt[...,-1]-opt[...,-2]<1.e-10).sum())


def run(proc,seed,src):
    doc = read(src/f'{seed}.json.gz')
    model = read(ROOT/'stateonly_1420/results/fit.json')['models'][doc['weights']]
    packet,truth,code,fresh,both,_ = materials(seed)
    assert np.array_equal(truth,targets(seed).reshape(16,4,8))
    rng = np.random.default_rng(71230000+seed)
    affected,one = rng.integers(4,size=(2,16))
    two = (one+rng.integers(1,4,size=16))%4
    for label,v in zip(('affected','first','second'),(affected,one,two)):
        assert v.tolist()==doc[label]
    roles = np.tile(fresh,(2,1,1))
    results = {}
    for j,key in enumerate(ARMS):
        table = truth.copy()
        if key.startswith(('swap','alias')):
            for i,r in enumerate(affected):
                table[i,r,4+one[i]] = truth[i,r,4+two[i]]
                if key.startswith('swap'):
                    table[i,r,4+two[i]] = truth[i,r,4+one[i]]
        x = np.tile(both[:192],(2,1,1))
        t,i = np.indices((192,16))
        switch = table[i,fresh[:,:,0],4+fresh[:,:,1]]
        x[t+192,i,4+switch] = 1-x[t,i,4+switch]
        expected = answers(table,roles,x)
        assert (expected[:192]!=expected[192:]).all()
        state = doc['record']['states'][-1][j]
        scores = (np.asarray(model['bank'])@state['matrix']).reshape(16,4,2,4,4)
        slots = np.array([[[tab[h].index(s) for s in names[h][:4]] for h in range(3)]
                          for tab,names in zip(state['names'],code,strict=True)]).transpose(1,0,2)
        assert ask(proc,dict(public=model,packet=dict(questions=packet[1]['questions'],observations=x.tolist()))) is True
        raw = ask(proc,state)
        group = {}
        for m in ('last','last_one','soft'):
            index = np.array(raw[m]['address'])
            addr = ordered(index,slots)
            pred = answers(addr.reshape(16,4,8),roles,x)
            assert pred.tolist()==raw[m]['pred']
            correct = pred==expected
            pairs = correct[:192]&correct[192:]
            good,mask = masks(addr,table.reshape(16,4,2,4))
            assert np.array_equal(mask.sum((1,2,3)),pairs.sum(0))
            focus = int(pairs[fresh[:,:,0]==affected].sum())
            assert focus==mask[LANES,affected].sum()
            if m=='last':
                prior,old = pairs,mask
            gain,loss = int((~prior&pairs).sum()),int((prior&~pairs).sum())
            assert gain==(~old&mask).sum() and loss==(old&~mask).sum()
            row = dict(pairs=int(pairs.sum()),focus=focus,rest=int(pairs.sum()-focus),gain=gain,loss=loss,
                       bad=int((~good).sum()),bad_lamps=int((~good[LANES,affected,1]).sum()),
                       digest=hashlib.sha256(encode(pred.tolist())).hexdigest())
            if m!='soft':
                assert row==doc['scores'][key][m]
            else:
                row['near'] = audit(scores,index)
            row['repeat_groups'] = int((penalty(index)>0).sum())
            group[m] = row
        results[key] = group
    return results


def tally(worlds):
    totals,checks = {},{}
    for k in ARMS:
        group = [w[k] for w in worlds.values()]
        t = {m:{f:sum(r[m][f] for r in group) for f in group[0][m] if f!='digest'} for m in group[0]}
        totals[k] = t
        checks[k+'_each'] = all(r['soft']['pairs']>=r['last']['pairs'] for r in group)
        if not k.startswith('stable'):
            for f in ('focus','rest'):
                checks[k+'_'+f] = t['soft'][f]>=t['last'][f]
        if k.startswith('alias'):
            checks[k+'_vs_one'] = t['soft']['focus']>t['last_one']['focus']
    total = {m:sum(t[m]['pairs'] for t in totals.values()) for m in ('soft','last','last_one')}
    checks['total'] = total['soft']>max(total['last'],total['last_one'])
    return dict(worlds=worlds,totals=totals,checks=checks,total=total,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    src,dest = map(Path,sys.argv[1:])
    with process(HERE/'reader.py') as proc:
        results = {str(seed):run(proc,seed,src) for seed in SEEDS}
        proc.stdin.close()
        assert proc.wait(timeout=10)==0
    report = tally(results)
    data = gzip.compress(encode(report),mtime=0)
    dest.mkdir(exist_ok=True)
    out = dest/'scores.json.gz'
    if not out.exists():
        out.write_bytes(data)
    assert out.read_bytes()==data
    print(report['checks'])
