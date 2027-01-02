"""Archived trajectories. Separated voting and Chinese test processes."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from prepare import DEV, HIST, ROOT, save, candidates, questions96
from peers_1444.study import audit, worker
from retest_1440.study import (process, ask, ARMS, LANES, ordered, read, materials,
                               noise, answers, test)


def check_trials(output, base, slots, roles, obs, y):
    evidence = output['evidence']
    skip = np.array(evidence['discard'][1])
    peers = np.array(evidence['decisions']['peers'])
    groups = {tuple(v) for v in np.argwhere((peers>=0).any(2))}
    expected = {k:np.full_like(peers,-1) for k in ('sparse','dense')}
    for row in output['trials']:
        i,r = row['lane'],row['room']
        groups.remove((i,r))
        room = slots[0,i].tolist().index(r)
        where = (roles[:,i,0]==room)&~skip[:,i]
        pos = [k for k in range(8) if peers[i,r,k]>=0]
        assert pos==row['positions'] and len(row['hits'])==2**len(pos)
        options = []
        for size in range(len(pos)+1):
            for subset in combinations(pos,size):
                trial = base.copy()
                for k in subset:
                    ix = slots[2 if k<4 else 1,i].tolist().index(k%4)+4*(k>=4)
                    trial[i,room,ix] = peers[i,r,k]
                hits = int((answers(trial,roles,obs)[where,i]==y[where,i]).sum())
                mask = sum(1<<pos.index(k) for k in subset)
                assert hits==row['hits'][mask]
                options.append((hits,subset))
        best = max(v for v,_ in options)
        assert best>row['hits'][0]
        for name,direction in [('sparse',1),('dense',-1)]:
            winners = [v for n,v in options[::direction] if n==best]
            chosen = winners[0] if len(winners)==1 or len(winners[0])!=len(winners[1]) else ()
            assert sum(1<<pos.index(k) for k in chosen)==row['selected'][name]
            for k in chosen:
                expected[name][i,r,k] = peers[i,r,k]
    assert not groups
    for k,v in expected.items():
        assert np.array_equal(v,output['actions'][k])


def run(seed,folder,group,vote,reader):
    name = f'{seed}.json.gz'
    if seed in DEV:
        src = ROOT/'trajectory_1442/results'
        pre,end = read(src/name),read(src/('end-'+name))
        archive = read(ROOT/'peers_1444/results'/name)
    else:
        assert seed in HIST
        pre = read(ROOT/'retest_1440/results'/name)
        end = read(ROOT/'equal_1441/results/scores.json.gz')['worlds'][str(seed)]
        archive = None
    assert pre['seed']==end['seed']==seed and pre['peak_error']<1.e-9
    model = read(ROOT/'stateonly_1420/results/fit.json')['models'][pre['weights']]
    packet,truth,code,fresh,both,_ = materials(seed)
    affected,a,b = [np.array(pre[k]) for k in ('affected','first','second')]
    options,obs = candidates(seed)
    texts = np.array(read(folder/('text-'+name))).reshape(288,8,16)
    extra = seed+3210000
    r2,x2 = (p[:96,0] for p in candidates(extra))
    q2 = np.array(questions96(extra+14460000,r2,code,'extra')).reshape(96,16)
    delta = noise(seed+5710000)[:96,[0,2,0,2,0,2]]
    results = {}
    for j in (2*group,2*group+1):
        key = ARMS[j]
        state = pre['record']['states'][-1][j]
        slots = np.array([[[tab[h].index(s) for s in names[h][:4]] for h in range(3)]
                          for tab,names in zip(state['names'],code,strict=True)]).transpose(1,0,2)
        table = truth.copy()
        if key.startswith(('swap','alias')):
            table[LANES,affected,4+a] = truth[LANES,affected,4+b]
            if key.startswith('swap'):
                table[LANES,affected,4+b] = truth[LANES,affected,4+a]
        x = np.tile(both[:192],(2,1,1))
        t,i = np.indices((192,16))
        x[t+192,i,4+table[i,fresh[:,:,0],4+fresh[:,:,1]]] ^= 1
        roles = np.tile(fresh,(2,1,1))
        expected = answers(table,roles,x)
        assert (expected[:192]!=expected[192:]).all()
        query = dict(questions=packet[1]['questions'],observations=x.tolist())
        assert ask(reader,dict(public=model,packet=query)) is True
        idx = (np.arange(192,288)[:,None],np.array(pre['record']['picks'])[192:,j],LANES)
        results[key] = {}
        for stream,(q,r,v) in [('retry',(texts[idx],options[idx],obs[idx])),('random',(q2,r2,x2))]:
            ref = end['results'][key][stream]
            last = ref['state']
            assert state['names']==last['names']
            avg = dict(names=state['names'],matrix=((np.array(state['matrix'])+last['matrix'])/2).tolist())
            y = np.array(pre['results'][key][stream])
            assert np.array_equal((answers(table,r,v)+delta[:,j])%4,y)
            out = ask(vote,dict(public=model,state=avg,old=state,questions=q.tolist(),obs=v.tolist(),reply=y.tolist()))
            ev = out['evidence']
            if archive:
                assert ev==archive['results'][key][stream]['evidence']
            addresses = {m:(np.array(model['bank'])@s['matrix']).argmax(-1).reshape(16,4,8)
                         for m,s in [('old',state),('last',last),('avg',avg)]}
            for m,d in {**ev['decisions'],**out['actions']}.items():
                addresses[m] = np.where(np.asarray(d)<0,addresses['avg'],d)
            canonical = {m:ordered(z.reshape(16,4,2,4),slots).reshape(16,4,8) for m,z in addresses.items()}
            base = canonical['avg']
            audit(canonical['old'],base,r,v,y,slots,ev)
            check_trials(out,base,slots,r,v,y)
            pred = ask(reader,dict(names=state['names'],addresses={m:z.tolist() for m,z in addresses.items()}))
            prior = None
            scores = {}
            for m,z in canonical.items():
                args = (z.reshape(16,4,2,4),np.asarray(pred[m]),roles,x,table,expected,affected)
                row,prior = test(*args,prior)
                if m=='old':
                    assert row==pre['results'][key]['scores']['last']
                if m in ('last','avg'):
                    assert row==ref['scores'][m]
                if m=='avg':
                    _,mean = test(*args,None)
                if m not in ('old','last','avg'):
                    rel,_ = test(*args,mean)
                    fixed = (base!=table)&(z==table)
                    lost = (base!=table)&(canonical['peers']==table)&(z!=table)
                    row.update(vs_gain=rel['gain'],vs_loss=rel['loss'],fixed=int(fixed.sum()),
                               removed_fixed=int(lost.sum()),damaged=int(((base==table)&(z!=table)).sum()),
                               other=int(((base!=table)&(z!=base)&(z!=table)).sum()))
                    assert row['bad']==scores['avg']['bad']+row['damaged']-row['fixed']
                if archive and m not in ('dense','sparse'):
                    known = archive['results'][key][stream]['scores'][m]
                    assert all(known[k]==n for k,n in row.items() if k!='removed_fixed')
                scores[m] = row
            results[key][stream] = dict(scores=scores,**out)
    return dict(seed=seed,results=results)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    seed,folder,group = int(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
    assert group in range(3)
    with process(ROOT/'subsets_1446/choose.py') as vote,worker('read') as reader:
        doc = run(seed,folder,group,vote,reader)
        for child in (vote,reader):
            child.stdin.close()
            assert child.wait(timeout=10)==0
    save(folder,f'group{group}-{seed}.json.gz',doc)
