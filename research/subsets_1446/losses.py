"""Post-hoc decomposition of old-answer loss, using archived predictions only."""
from collections import Counter
from pathlib import Path
import json
import sys

import numpy as np

from prepare import ROOT, DEV, HIST
from retest_1440.study import read, ordered, masks, LANES, ARMS, candidates, answers
from stateonly_1420.train import labels, scenario


def inspect(seed):
    filename = f'{seed}.json.gz'
    src = ROOT/'trajectory_1442/results'
    if seed in DEV:
        pre = read(src/filename)
        end = read(src/('end-'+filename))
    else:
        assert seed in HIST
        pre = read(ROOT/'retest_1440/results'/filename)
        end = read(ROOT/'equal_1441/results/scores.json.gz')['worlds'][str(seed)]
    archive = read(ROOT/'subsets_1446/results'/filename)
    bank = np.array(read(ROOT/'stateonly_1420/results/fit.json')['models'][pre['weights']]['bank'])
    code = labels(seed+500000)
    truth = scenario(seed)[1]
    affected,a,b = [np.array(pre[k]) for k in ('affected','first','second')]
    pool = candidates(seed)
    random = tuple(x[:96,0] for x in candidates(seed+3210000))
    result = {}
    for j,arm in enumerate(ARMS):
        state = pre['record']['states'][-1][j]
        slots = np.array([[[tab[h].index(s) for s in names[h][:4]] for h in range(3)]
                          for tab,names in zip(state['names'],code,strict=True)]).transpose(1,0,2)
        def order(z):
            return ordered(z.reshape(16,4,2,4),slots).reshape(16,4,8)
        target = truth.copy()
        if arm.startswith(('swap','alias')):
            target[LANES,affected,4+a]=truth[LANES,affected,4+b]
            if arm.startswith('swap'):
                target[LANES,affected,4+b]=truth[LANES,affected,4+a]
        old = order((bank@state['matrix']).argmax(-1))
        picks = np.array(pre['record']['picks'])[192:,j]
        retry = tuple(x[np.arange(192,288)[:,None],picks,LANES] for x in pool)
        result[arm] = {}
        for stream,(r,x) in [('retry',retry),('random',random)]:
            row = archive['results'][arm][stream]
            new = end['results'][arm][stream]['state']
            avg = order((bank@((np.array(state['matrix'])+new['matrix'])/2)).argmax(-1))
            chosen = order(np.array(row['actions']['sparse']))
            final = np.where(chosen<0,avg,chosen)
            def correct(z,m):
                good,pairs = masks(z.reshape(16,4,2,4),target.reshape(16,4,2,4))
                assert pairs.sum()==row['scores'][m]['pairs'] and (~good).sum()==row['scores'][m]['bad']
                return pairs
            o,u,f = correct(old,'old'),correct(avg,'avg'),correct(final,'sparse')
            n = dict(inherited=int((o&~u&~f).sum()),recovered=int((o&~u&f).sum()),
                     introduced=int((o&u&~f).sum()),lost_new=int((~o&u&~f).sum()))
            assert n['inherited']+n['recovered']==row['scores']['avg']['loss']
            assert n['inherited']+n['introduced']==row['scores']['sparse']['loss']
            assert n['introduced']+n['lost_new']==row['scores']['sparse']['vs_loss']
            # For diagnosis only, compare each disagreement against resetting that row to the old choice.
            y = np.array(pre['results'][arm][stream])
            keep = ~np.array(row['evidence']['discard'][1])
            pred = answers(avg,r,x)
            breaks = []
            for key in zip(*np.where((old==target)&(avg!=target))):
                lane,room,k = key
                trial = avg.copy()
                trial[key] = old[key]
                effect = (answers(trial,r,x)==y).astype(int)-(pred==y)
                votes = (effect[:,lane]*keep[:,lane]).reshape(3,32).sum(1)
                local = [int(lane),int(slots[0,lane,room]),int(slots[2 if k<4 else 1,lane,k%4]+4*(k>=4))]
                saved = row['evidence']['gain'][1][local[0]][local[1]][local[2]]
                assert votes.tolist()==[w[old[key]] for w in saved]
                breaks.append(dict(local=local,restored=bool(final[key]==target[key]),windows=votes.tolist(),
                                   eligible=bool(votes.sum()>=2 and (votes>0).sum()>=2)))
            n.update(old_broken=len(breaks),old_restored=sum(v['restored'] for v in breaks),
                     old_left_eligible=sum(v['eligible'] and not v['restored'] for v in breaks))
            result[arm][stream]=dict(counts=n,breaks=breaks)
    return result


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    seeds = {'dev':DEV,'history':HIST}[sys.argv[1]]
    worlds = {str(s):inspect(s) for s in seeds}
    totals = {}
    for s in ('retry','random'):
        subtotal = Counter()
        for w in worlds.values():
            for g in w.values():
                subtotal.update(g[s]['counts'])
        totals[s] = dict(subtotal)
    print(totals)
    path = Path(sys.argv[2])/('losses_'+sys.argv[1]+'.json')
    data = (json.dumps(dict(worlds=worlds,summary=totals),sort_keys=True,indent=2)+'\n').encode()
    if not path.exists():
        path.write_bytes(data)
    assert path.read_bytes()==data
