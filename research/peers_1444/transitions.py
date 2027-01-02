"""Post-hoc paired decision audit. Use only after the main study is archived."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from stateonly_1420.train import scenario, labels, read
from peers_1444.score import SEEDS, ARMS
from prefix_1432.study import noise, candidates, answers


def inspect(seed):
    src = HERE.parent/'trajectory_1442/results'
    pre = read(src/f'{seed}.json.gz')
    end = read(src/f'end-{seed}.json.gz')
    output = read(HERE/'results'/f'{seed}.json.gz')
    bank = np.array(read(HERE.parent/'stateonly_1420/results/fit.json')['models'][pre['weights']]['bank'])
    truth = scenario(seed)[1]
    code = labels(seed+500000)
    block = noise(seed+5710000)[:96,2]!=0
    roles, observations = candidates(seed)
    random = tuple(x[:96,0] for x in candidates(seed+3210000))
    changes = []
    for j, arm in enumerate(ARMS):
        state = pre['record']['states'][-1][j]
        expected = np.full((16,4,8), -1)
        for i, names in enumerate(state['names']):
            real = truth[i].copy()
            room, a, b = (pre[k][i] for k in ('affected','first','second'))
            if not arm.startswith('stable'):
                real[room,4+a] = truth[i,room,4+b]
                if arm.startswith('swap'):
                    real[room,4+b] = truth[i,room,4+a]
            for r in range(4):
                dest = names[0].index(code[i][0][r])
                for k in range(8):
                    h = 2 if k<4 else 1
                    pos = names[h].index(code[i][h][k%4])+4*(k>=4)
                    expected[i,dest,pos] = real[r,k]
        assert (expected>=0).all()
        picked = np.array(pre['record']['picks'])[192:,j]
        chosen = tuple(x[np.arange(192,288)[:,None], picked, np.arange(16)] for x in (roles,observations))
        for stream, (r,xobs) in [('retry',chosen),('random',random)]:
            loc = r[:,:,0]
            local = r.copy()
            for i,names in enumerate(state['names']):
                for col, h in enumerate((0,1,2,2)):
                    mapping = np.array([names[h].index(c) for c in code[i][h][:4]])
                    local[:,i,col] = mapping[r[:,i,col]]
            item = output['results'][arm][stream]
            stats = item['scores']
            new = end['results'][arm][stream]['state']
            base = (bank@((np.array(state['matrix'])+new['matrix'])/2)).argmax(-1).reshape(16,4,8)
            assert (base!=expected).sum()==stats['avg']['bad']
            evidence = item['evidence']
            _, mask, shifted = np.asarray(evidence['discard'])
            for i in range(16):
                for r in range(4):
                    take = loc[:,i]==r
                    assert np.array_equal(np.roll(mask[take,i],take.sum()//2),shifted[take,i])
            bad = block if arm.endswith('block') else np.zeros_like(block)
            reply = np.array(pre['results'][arm][stream])
            assert np.array_equal(answers(expected,local,xobs)!=reply,bad)
            original = answers(base,local,xobs)
            for method, removed in [('peers',mask),('rotated',shifted)]:
                assert (removed & bad).sum()==stats[method]['tp']
                assert (removed & ~bad).sum()==stats[method]['fp']
            methods = ('windows','peers')
            x, y = [np.asarray(evidence['decisions'][m]) for m in methods]
            counts = [Counter(),Counter()]
            for index in zip(*np.where((x>=0)|(y>=0))):
                def kind(value):
                    if value<0:
                        return 'skip'
                    assert value!=base[index]
                    if base[index]==expected[index]:
                        return 'damaged'
                    return 'fixed' if value==expected[index] else 'other'
                a, b = kind(x[index]), kind(y[index])
                counts[0][a]+=1
                counts[1][b]+=1
                changes.append(dict(arm=arm,stream=stream,local=list(map(int,index)),before=a,after=b,
                                    first=int(x[index]),second=int(y[index])))
                if b!='skip':
                    trial = base.copy()
                    trial[index] = y[index]
                    gain = (answers(trial,local,xobs)==reply).astype(int)-(original==reply)
                    lane = index[0]
                    def windows(keep):
                        return (gain[:,lane]*keep[:,lane]).reshape(3,32).sum(1).tolist()
                    pieces = dict(clean=windows(~mask & ~bad),noisy=windows(~mask & bad),
                                  lost=windows(mask & ~bad),filtered=windows(mask & bad))
                    for m, keep in [(0,np.ones_like(mask)),(1,~mask)]:
                        assert windows(keep)==np.array(evidence['gain'][m][lane])[index[1],index[2],:,y[index]].tolist()
                    pieces['kept_wrong_support'] = (np.flatnonzero((gain[:,lane]>0) & ~mask[:,lane] & bad[:,lane])+1).tolist()
                    pieces['wrong_steps'] = (np.flatnonzero(bad[:,lane])+1).tolist()
                    changes[-1]['votes'] = pieces
            for method, count in zip(methods, counts, strict=True):
                assert all(count[k]==stats[method][k] for k in ('damaged','fixed','other'))
    return changes


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    worlds = {str(seed):inspect(seed) for seed in SEEDS}
    totals = {stream:dict(Counter(row['before']+'_'+row['after'] for rows in worlds.values()
                                  for row in rows if row['stream']==stream)) for stream in ('retry','random')}
    data = (json.dumps(dict(worlds=worlds,totals=totals),indent=2,sort_keys=True)+'\n').encode()
    dest = Path(sys.argv[1])/'transitions.json'
    if not dest.exists():
        dest.write_bytes(data)
    assert dest.read_bytes()==data
    print(totals)
