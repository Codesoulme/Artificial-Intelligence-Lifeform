"""Score per-room choices with correctly aligned and shifted labels."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT))
from alias_1437.study import (SEEDS,ARMS,LANES,process,ask,materials,encode,read,ordered,masks,
                              answers,questions96,candidates)
from blindread_1430.reader import reader,prepare

METHODS = ('last','soft','last_one')


def test(addr,pred,roles,x,table,expected,affected,old):
    direct = answers(addr.reshape(16,4,8),roles,x)
    assert np.array_equal(pred,direct)
    answer_ok = direct==expected
    pairs = answer_ok[:192]&answer_ok[192:]
    good,check = masks(addr,table.reshape(16,4,2,4))
    assert np.array_equal(pairs.sum(0),check.sum((1,2,3)))
    focus = int(check[LANES,affected].sum())
    assert focus==pairs[roles[:192,:,0]==affected].sum()
    if old is None:
        old = (check,pairs)
    gain,loss = int((pairs&~old[1]).sum()),int((~pairs&old[1]).sum())
    assert gain==(check&~old[0]).sum() and loss==(~check&old[0]).sum()
    return dict(pairs=int(check.sum()),focus=focus,rest=int(check.sum()-focus),bad=int((~good).sum()),
                gain=gain,loss=loss,digest=hashlib.sha256(encode(direct.tolist())).hexdigest()),old


def run(src,seed,proc,worker,baseline):
    doc = read(src/f'{seed}.json.gz')
    model = read(ROOT/'stateonly_1420/results/fit.json')['models'][doc['weights']]
    packet,truth,code,fresh,both,_ = materials(seed)
    affected,one,two = [np.array(doc[k]) for k in ('affected','first','second')]
    options,obs = candidates(seed)
    texts = questions96(seed+14460000,options.reshape(-1,16,4),code,'extra')
    texts = np.asarray(texts).reshape(288,8,16)
    roles = np.tile(fresh,(2,1,1))
    results = {}
    for j,key in enumerate(ARMS):
        state = doc['record']['states'][-1][j]
        selected = (np.arange(192,288)[:,None],np.asarray(doc['record']['picks'])[192:,j],LANES)
        sent = np.asarray(doc['record']['feedback'])[192:,j]
        choice = ask(worker,dict(public=model,state=state,texts=texts[selected].tolist(),
                                x=obs[selected].tolist(),y=sent.tolist()))
        slots = np.array([[[tab[h].index(s) for s in names[h][:4]] for h in range(3)]
                          for tab,names in zip(state['names'],code,strict=True)]).transpose(1,0,2)
        table = truth.copy()
        if key.startswith(('swap','alias')):
            table[LANES,affected,4+one] = truth[LANES,affected,4+two]
            if key.startswith('swap'):
                table[LANES,affected,4+two] = truth[LANES,affected,4+one]
        x = np.tile(both[:192],(2,1,1))
        t,i = np.indices((192,16))
        x[t+192,i,4+table[i,fresh[:,:,0],4+fresh[:,:,1]]] ^= 1
        expected = answers(table,roles,x)
        query = dict(questions=packet[1]['questions'],observations=x.tolist())
        assert ask(proc,dict(public=model,packet=query)) is True
        raw = ask(proc,state)
        names = prepare(model,query)[0]
        pick = np.array([[reader.indices(state['names'][i],s,False)[0] for i,s in enumerate(line)] for line in names])
        assert np.array_equal(pick,slots[0,LANES,fresh[:,:,0]])
        addr = np.stack([ordered(raw[m]['address'],slots) for m in METHODS])
        pred = np.stack([raw[m]['pred'] for m in METHODS])
        old = None
        for n,m in enumerate(METHODS):
            prior,old = test(addr[n],pred[n],roles,x,table,expected,affected,old)
            ref = baseline[str(seed)][key][m]
            assert all(v==ref[k] for k,v in prior.items())
        # Reconstruct feedback support using actual latent roles, independently of the text parser.
        observed = np.stack([answers(a.reshape(16,4,8),options[selected],obs[selected]) for a in addr],-1)
        rooms = options[selected][:,:,0,None]==np.arange(4)
        detail = {}
        for shift,method in enumerate(('matched','shifted')):
            same = observed==np.roll(sent,shift,axis=0)[:,:,None]
            totals = (rooms[:,:,:,None]&same[:,:,None,:]).sum(0)
            assert np.array_equal(totals,np.asarray(choice['votes'])[shift,LANES[:,None],slots[0]])
            mask = np.asarray(choice['choice'])[shift]
            canonical = mask[LANES[:,None],slots[0]]
            assert np.array_equal(canonical,totals.argmax(-1))
            option = np.tile(mask[LANES,pick],(2,1))
            answer = np.take_along_axis(pred,option[None],axis=0)[0]
            chosen = addr[canonical,LANES[:,None],np.arange(4)]
            row,_ = test(chosen,answer,roles,x,table,expected,affected,old)
            row.update(last=int((mask==0).sum()),soft=int((mask==1).sum()),hard=int((mask==2).sum()))
            detail[method] = row
        results[key] = dict(scores=detail,votes=choice)
    return results


def tally(worlds,base):
    totals,checks = {},{}
    for key in ARMS:
        group = [w[key]['scores'] for w in worlds.values()]
        t = {m:{k:sum(v[m][k] for v in group) for k in group[0][m] if k!='digest'} for m in group[0]}
        totals[key] = t
        checks[key+'_each'] = all(w[key]['scores']['matched']['pairs']>=base['worlds'][s][key]['last']['pairs']
                                  for s,w in worlds.items())
        if not key.startswith('stable'):
            for k in ('focus','rest'):
                checks[key+'_'+k] = t['matched'][k]>=base['totals'][key]['last'][k]
    for s in ('952733','954797'):
        checks[s] = worlds[s]['alias_block']['scores']['matched']['focus']>=base['worlds'][s]['alias_block']['last']['focus']
    counts = {m:sum(t[m]['pairs'] for t in totals.values()) for m in ('matched','shifted')}
    checks['overall'] = counts['matched']>max(counts['shifted'],*base['total'].values())
    return dict(totals=totals,worlds=worlds,checks=checks,keep=all(checks.values()),counts=counts)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    src,prev,dest = map(Path,sys.argv[1:])
    base = read(prev/'scores.json.gz')
    with process(ROOT/'soft_1438/reader.py') as proc,process(HERE/'vote.py') as worker:
        results = {str(seed):run(src,seed,proc,worker,base['worlds']) for seed in SEEDS}
        for child in (proc,worker):
            child.stdin.close()
            assert child.wait(timeout=10)==0
    report = tally(results,base)
    data = gzip.compress(encode(report),mtime=0)
    dest.mkdir(exist_ok=True)
    out = dest/'scores.json.gz'
    if not out.exists():
        out.write_bytes(data)
    assert out.read_bytes()==data
    print(report['checks'])
