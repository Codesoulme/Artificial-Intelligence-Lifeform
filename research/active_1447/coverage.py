"""Post-hoc only. Which old wrong addresses are exposed by selected, clean feedback?"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from prepare import ROOT, HERE, origin, HIST, DEV, labels, candidates, read
from learn import ARMS, POLICIES, LANES, positions, target, answers, noise
from stateonly_1420.train import scenario
from retest_1440.study import ordered


def inspect(seed):
    pre,model = origin(seed)
    bank = np.array(model['bank'])
    code = labels(seed+500000)
    truth = scenario(seed)[1]
    data = read(HERE/'results'/f'learned-{seed}.json.gz')['results']
    roles,x = candidates(seed+3210000)
    delta = noise(seed+5710000)[:96,[0,2,0,2,0,2]]
    result = {}
    for j,arm in enumerate(ARMS):
        state = pre['record']['states'][-1][j]
        slots = positions(state,code)
        start = np.array(state['matrix'])
        def decode(m):
            return ordered((bank@m).argmax(-1).reshape(16,4,2,4),slots).reshape(16,4,8)
        old = decode(start)
        gold = target(pre,truth,arm)
        keys = list(zip(*np.where(old!=gold)))
        rows = [dict(key=list(map(int,key))) for key in keys]
        for policy in POLICIES:
            trial = data[arm][policy]
            select = np.arange(96)[:,None],np.array(trial['picks']),LANES
            r,v = roles[select],x[select]
            true = answers(gold,r,v)
            base = answers(old,r,v)
            assert np.array_equal((true+delta[:,j])%4,trial['feedback'])
            end = decode((start+trial['matrix'])*.5)
            for key,row in zip(keys,rows,strict=True):
                i = key[0]
                single = old.copy()
                single[key] = gold[key]
                move = answers(single,r,v)[:,i]
                hits = (base[:,i]!=true[:,i])&(move==true[:,i])&(delta[:,j,i]==0)
                assert (r[hits,i,0]==key[1]).all()
                row[policy]=dict(support=int(hits.sum()),windows=int(hits.reshape(3,32).any(1).sum()),
                                 fixed=bool(end[key]==gold[key]))
        result[arm] = rows
    return result


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    seeds = {'history':HIST,'dev':DEV}[sys.argv[1]]
    worlds = {str(s):inspect(s) for s in seeds}
    totals = {}
    for p in POLICIES:
        rows = [v[p] for w in worlds.values() for arms in w.values() for v in arms]
        covered = [v for v in rows if v['support']]
        totals[p]=dict(n=len(rows),covered=len(covered),support=sum(v['support'] for v in rows),
                       multi=sum(v['windows']>=2 for v in rows),fixed=sum(v['fixed'] for v in rows),
                       fixed_covered=sum(v['fixed'] for v in covered),maximum=max(v['support'] for v in rows))
    path = Path(sys.argv[2])/('coverage_'+sys.argv[1]+'.json')
    data = (json.dumps(dict(worlds=worlds,totals=totals),sort_keys=True,indent=2)+'\n').encode()
    if not path.exists():path.write_bytes(data)
    assert path.read_bytes()==data
