"""Replay selected replies. The route worker gets no world labels."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from switch_1434.study import (SEEDS,ARMS,process,ask,read,encode,materials,answers,candidates,
                               questions96,canonical,masks,LANES)
from blindread_1430.reader import prepare,reader


def counts(old,code,bank,role,x,feedback):
    addr = canonical(old,code,bank).argmax(-1).reshape(16,4,8)
    pred = answers(addr,role,x)
    rooms = role[:,:,0,None]==np.arange(4)
    return rooms.sum(0), (rooms&(pred==feedback)[:,:,None]).sum(0)


def run(seed,path,router,reader_proc):
    doc = read(path/f'{seed}.json.gz')
    assert doc['seed']==seed and doc['arms']==ARMS
    public = read(ROOT/'stateonly_1420/results/fit.json')['models'][doc['weights']]
    rec = doc['record']
    packets,truth,code,fresh,x,_ = materials(seed)
    affected = np.array(doc['affected'])
    target = np.arange(4)==affected[:,None]
    altered = truth.copy()
    altered[LANES,affected,:4] = (altered[LANES,affected,:4]+1)%4
    roles,obs = candidates(seed)
    raw = questions96(seed+14460000,roles.reshape(-1,16,4),code,'extra')
    texts = np.asarray(raw).reshape(288,8,16)
    assert ask(reader_proc,dict(public=public,packets=[packets[1]])) is True
    parsed = prepare(public,packets[1])[0]
    times = np.arange(192,288)[:,None]
    result = {}
    for j,key in enumerate(ARMS):
        old,last = [a[j] for a in rec['states']]
        assert old['names']==last['names']
        pick = np.asarray(rec['picks'])[192:,j]
        y = np.asarray(rec['feedback'])[192:,j]
        selected = (times,pick,LANES)
        reply = ask(router,dict(public=public,old=old,text=texts[selected].tolist(),
                                obs=obs[selected].tolist(),feedback=y.tolist()))
        slots = np.array([[tab[0].index(s) for s in keys[0][:4]]
                          for tab,keys in zip(old['names'],code,strict=True)])
        def ordered(arr):
            return np.asarray(arr)[LANES[:,None],slots]
        n,h = counts(old,code,public['bank'],roles[selected],obs[selected],y)
        assert np.array_equal(ordered(reply['count']),n) and np.array_equal(ordered(reply['hits']),h)
        flag = np.array(reply['switch'])
        switch = ordered(flag)
        assert np.array_equal(switch,(n>=8)&(h*2<n))
        names = old['names']
        picked = np.array([[reader.indices(names[i],s,False)[0] for i,s in enumerate(row)]
                           for row in parsed])
        assert np.array_equal(picked,slots[LANES,fresh[:,:,0]])
        mean = dict(names=names,matrix=((np.array(old['matrix'])+last['matrix'])*.5).tolist())
        ref = doc['scores'][key]
        pred,addr = {},{}
        for k,state in [('last',last),('mean',mean)]:
            ans, = ask(reader_proc,dict(state=state,count=1))
            assert hashlib.sha256(encode(ans)).hexdigest()==ref[k]['digest']
            pred[k] = np.asarray(ans)
            addr[k] = canonical(state,code,public['bank']).argmax(-1)
        table = truth if j<3 else altered
        expected = answers(table,np.tile(fresh,(2,1,1)),x)
        rows = {}
        for name,mask in [('gate',flag),('rotate',np.roll(flag,1,axis=1))]:
            use = np.tile(mask[LANES,picked],(2,1))
            combined = np.where(use,pred['last'],pred['mean'])
            ok = combined==expected
            pairs = ok[:192]&ok[192:]
            physical = np.where(ordered(mask)[:,:,None,None],addr['last'],addr['mean'])
            good,check = masks(physical,table.reshape(physical.shape))
            assert np.array_equal(combined,answers(physical.reshape(16,4,8),np.tile(fresh,(2,1,1)),x))
            assert np.array_equal(pairs.sum(0),check.sum((1,2,3)))
            focus = int(pairs[fresh[:,:,0]==affected].sum())
            assert focus==check[target].sum()
            rows[name] = dict(pairs=int(pairs.sum()),focus=focus,rest=int(pairs.sum()-focus),
                              bad=int((~good).sum()),digest=hashlib.sha256(encode(combined.tolist())).hexdigest())
        changed = target if j>=3 else np.zeros_like(target)
        stats = dict(false=int((switch&~changed).sum()),miss=int((~switch&changed).sum()),
                     detected=int((switch&changed).sum()),low=int((n<8).sum()))
        for part,loc in [('focus',target),('rest',~target)]:
            stats[part+'_n'] = int(n[loc].sum())
            stats[part+'_h'] = int(h[loc].sum())
        result[key] = dict(stats=stats,scores=rows,visits=n.tolist(),agree=h.tolist(),gate=switch.tolist())
    return result


def summarize(worlds,baseline):
    checks,totals = {},{}
    for key in ARMS:
        group = [worlds[str(s)][key] for s in SEEDS]
        stats = {k:sum(row['stats'][k] for row in group) for k in group[0]['stats']}
        rows = {m:{k:sum(row['scores'][m][k] for row in group) for k in ('pairs','focus','rest','bad')}
                for m in ('gate','rotate')}
        totals[key] = dict(stats=stats,**rows)
        b = baseline['totals'][key]
        g = rows['gate']
        if key.startswith('stable'):
            checks[key+'_each'] = all(r['scores']['gate']['pairs']>=baseline['worlds'][str(s)][key]['last']['pairs']
                                      for r,s in zip(group,SEEDS,strict=True))
            if not key.endswith('clean'):
                checks[key+'_gain'] = g['pairs']>b['last']['pairs']
        else:
            for k in ('focus','rest'):
                checks[key+'_'+k] = g[k]>=b['last'][k]
            if not key.endswith('clean'):
                checks[key+'_gain'] = g['pairs']>max(b['last']['pairs'],b['mean']['pairs'],rows['rotate']['pairs'])
    return dict(worlds=worlds,totals=totals,criteria=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    src,dest = map(Path,sys.argv[1:])
    with process(HERE/'route.py') as router,process(ROOT/'blindread_1430/reader.py') as proc:
        worlds = {str(seed):run(seed,src,router,proc) for seed in SEEDS}
        for child in (router,proc):
            child.stdin.close()
            assert child.wait(timeout=10)==0
    result = summarize(worlds,read(src/'score.json'))
    dest.mkdir(exist_ok=True)
    out = dest/'routes.json.gz'
    data = gzip.compress(encode(result),mtime=0)
    if not out.exists():
        out.write_bytes(data)
    assert out.read_bytes()==data
    print('keep',result['keep'])
