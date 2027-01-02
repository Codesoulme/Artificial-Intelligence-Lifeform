"""Post-hoc pair overlap and selected-question diagnosis. No policy sees the scoring key."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

from prepare import HERE, origin, HIST, DEV, candidates, read, labels
from learn import POLICIES, ARMS, LANES, target, positions, answers, noise
from retest_1440.study import ordered, masks
from stateonly_1420.train import scenario


def inspect(seed):
    pre,model = origin(seed)
    bank = np.array(model['bank'])
    src = HERE/'results'
    final = read(src/f'learned-{seed}.json.gz')['results']
    grades = read(src/f'graded-{seed}.json.gz')['results']
    code = labels(seed+500000)
    truth = scenario(seed)[1]
    delta = noise(seed+5710000)[:96,[0,2,0,2,0,2]]
    roles,obs = candidates(seed+3210000)
    results = {}
    for j,arm in enumerate(ARMS):
        state = pre['record']['states'][-1][j]
        slots = positions(state,code)
        gold = target(pre,truth,arm)
        start = np.array(state['matrix'])
        def decode(m):
            return ordered((bank@m).argmax(-1).reshape(16,4,2,4),slots).reshape(16,4,8)
        def correct(table):
            return masks(table.reshape(16,4,2,4),gold.reshape(16,4,2,4))[1]
        old = decode(start)
        o = correct(old)
        result = {}
        for policy in POLICIES:
            record = final[arm][policy]
            m = decode((start+np.asarray(record['matrix']))/2)
            z = correct(m)
            ref = grades[arm][policy+'_avg']
            assert z.sum()==ref['pairs'] and (o&~z).sum()==ref['loss'] and (~o&z).sum()==ref['gain']
            if policy=='first':
                f=z
            indices=(np.arange(96)[:,None],np.array(record['picks']),LANES)
            r,x = roles[indices],obs[indices]
            y = np.array(record['feedback'])
            real,previous = answers(gold,r,x),answers(old,r,x)
            assert np.array_equal((real+delta[:,j])%4,y)
            clean = y==real
            useful = real!=previous
            def count(mask):return int(mask.sum())
            data = dict(common_loss=count(o&~f&~z),recovered=count(o&~f&z),new_loss=count(o&f&~z),
                        new_gain=count(~o&~f&z),missed_gain=count(~o&f&~z),
                        old_wrong_clean=count(useful&clean),old_wrong_noise=count(useful&~clean),
                        old_correct_noise=count(~useful&~clean),old_correct_clean=count(~useful&clean),
                        wrong_lamps=count((old[:,:,4:]==gold[:,:,4:])&(m[:,:,4:]!=gold[:,:,4:])),
                        wrong_pans=count((old[:,:,:4]==gold[:,:,:4])&(m[:,:,:4]!=gold[:,:,:4])))
            assert data['recovered']+data['new_gain']==ref['vs_gain']
            assert data['new_loss']+data['missed_gain']==ref['vs_loss']
            assert data['common_loss']+data['new_loss']==ref['loss']
            result[policy]=data
        results[arm]=result
    return results


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    seeds = {'history':HIST,'dev':DEV}[sys.argv[1]]
    worlds = {str(s):inspect(s) for s in seeds}
    totals = {}
    for label in ('clean','block','all'):
        totals[label] = {}
        for policy in POLICIES:
            counts = Counter()
            for world in worlds.values():
                for arm,row in world.items():
                    if label=='all' or arm.endswith(label):counts.update(row[policy])
            totals[label][policy] = dict(counts)
    path = Path(sys.argv[2])/('diagnosis_'+sys.argv[1]+'.json')
    data = (json.dumps(dict(worlds=worlds,totals=totals),sort_keys=True,indent=2)+'\n').encode()
    if not path.exists():path.write_bytes(data)
    assert path.read_bytes()==data
