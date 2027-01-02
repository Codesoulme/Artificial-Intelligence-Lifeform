"""Post-hoc attribution only. No training process receives the corruption mask."""
from pathlib import Path
import json
import sys

import numpy as np

from study import ROOT, SEEDS, LANES, ARMS, read, materials, candidates, noise, ordered, answers
from repair import choose


def inspect(seed):
    source = ROOT/'trajectory_1442/results'
    doc = read(source/f'{seed}.json.gz')
    end = read(source/f'end-{seed}.json.gz')
    frozen = read(ROOT/f'repair_1443/results/{seed}.json.gz')
    bank = np.array(read(ROOT/'stateonly_1420/results/fit.json')['models'][doc['weights']]['bank'])
    _, truth, code, _, _, _ = materials(seed)
    room, first, second = [np.array(doc[k]) for k in ('affected','first','second')]
    roles, obs = candidates(seed)
    random = tuple(a[:96,0] for a in candidates(seed+3210000))
    delta = noise(seed+5710000)[:96,2]
    result = {}
    for j, key in enumerate(ARMS):
        if not key.endswith('block'):
            continue
        state = doc['record']['states'][-1][j]
        table = truth.copy()
        if key.startswith(('swap','alias')):
            table[LANES, room, 4+first] = truth[LANES, room, 4+second]
            if key.startswith('swap'):
                table[LANES, room, 4+second] = truth[LANES, room, 4+first]
        slots = np.array([[[tab[h].index(s) for s in names[h][:4]] for h in range(3)]
                          for tab, names in zip(state['names'], code, strict=True)]).transpose(1,0,2)
        selected = (np.arange(192,288)[:,None],np.array(doc['record']['picks'])[192:,j],LANES)
        result[key] = {}
        for stream, (r,x) in {'retry':(roles[selected], obs[selected]),'random':random}.items():
            ref = frozen['results'][key][stream]
            new = end['results'][key][stream]['state']
            logits = bank @ ((np.array(state['matrix'])+new['matrix'])/2)
            base = ordered(logits.argmax(-1).reshape(16,4,2,4), slots).reshape(16,4,8)
            choices = np.array(ref['evidence']['decisions']['windows'])
            decisions = ordered(choices.reshape(16,4,2,4), slots).reshape(16,4,8)
            votes = np.array(ref['evidence']['gain'])
            assert np.array_equal(choose(votes)['windows'], choices)
            y = np.array(doc['results'][key][stream])
            assert np.array_equal(y,(answers(table,r,x)+delta)%4)
            pred = answers(base,r,x)
            rows = []
            for lane, a, k in np.argwhere(decisions>=0):
                v = int(decisions[lane,a,k])
                trial = base.copy()
                trial[lane,a,k] = v
                changed = answers(trial,r,x)[:,lane]
                gain = (changed==y[:,lane]).astype(int)-(pred[:,lane]==y[:,lane])
                corrupt = delta[:,lane]!=0
                live = np.flatnonzero(corrupt)
                assert live.size and live[-1]-live[0]+1==live.size
                clean_gain = np.where(corrupt,0,gain).reshape(3,32).sum(1)
                recorded = votes[0,lane,slots[0,lane,a],slots[2 if k<4 else 1,lane,k%4]+4*(k>=4),:,v]
                assert np.array_equal(recorded,gain.reshape(3,32).sum(1))
                kind = 'damaged' if base[lane,a,k]==table[lane,a,k] else ('fixed' if v==table[lane,a,k] else 'other')
                rows.append(dict(lane=int(lane),room=int(a),slot=int(k),kind=kind,
                                 span=[int(live[0]),int(live[-1])],cross=bool(live[0]//32!=live[-1]//32),
                                 votes=recorded.tolist(),clean=clean_gain.tolist(),
                                 clean_support=bool(clean_gain.sum()>=2 and (clean_gain>0).sum()>=2),
                                 corrupted_support=int(((gain>0)&corrupt).reshape(3,32).any(1).sum())))
            for kind in ('damaged','fixed','other'):
                assert sum(row['kind']==kind for row in rows)==ref['scores']['windows'][kind]
            result[key][stream] = rows
    return result


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    worlds = {str(s):inspect(s) for s in SEEDS}
    summary = {}
    for stream in ('retry','random'):
        summary[stream] = {}
        for kind in ('damaged','fixed','other'):
            rows = [r for w in worlds.values() for a in w.values() for r in a[stream] if r['kind']==kind]
            summary[stream][kind] = dict(n=len(rows),cross=sum(r['cross'] for r in rows),
                corrupt_two=sum(r['corrupted_support']>=2 for r in rows),
                clean_support=sum(r['clean_support'] for r in rows))
    print(summary)
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True)
    out = dest/'diagnosis.json'
    data = (json.dumps(dict(worlds=worlds,summary=summary),sort_keys=True,indent=2)+'\n').encode()
    if not out.exists():
        out.write_bytes(data)
    assert out.read_bytes()==data
