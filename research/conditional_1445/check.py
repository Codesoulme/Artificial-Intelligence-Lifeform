"""Post-hoc diagnostic of interaction between changes already chosen in T1444."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stateonly_1420.train import scenario, labels, read
from peers_1444.score import SEEDS, ARMS
from retest_1440.study import candidates, answers, masks, ordered, LANES


def supported(pieces):
    return sum(pieces)>=2 and sum(v>0 for v in pieces)>=2


def compare(context, base, key, choice, roles, obs, y, skip):
    lane, room, item = key
    def response(value):
        trial = context.copy()
        trial[key] = value
        return answers(trial,roles,obs)[:,lane]
    delta = (response(choice)==y[:,lane]).astype(int)-(response(base[key])==y[:,lane])
    pieces = np.where(skip[:,lane],0,delta).reshape(3,32).sum(1).tolist()
    # Independently follow the lamp and pan for each observation in the affected room.
    scalar = [0,0,0]
    for t,(r,light,off,on) in enumerate(roles[:,lane]):
        if r!=room or skip[t,lane]:
            continue
        x = obs[t,lane]
        for sign,value in ((1,choice),(-1,base[key])):
            lamp = value if item==4+light else context[lane,r,4+light]
            pan = on if x[4+lamp] else off
            idx = value if pan==item else context[lane,r,pan]
            if x[idx]==y[t,lane]:
                scalar[t//32]+=sign
    assert scalar==pieces
    return pieces


def revise(base, proposals, skip, roles, obs, y):
    full = np.where(proposals<0,base,proposals)
    revised = full.copy()
    traces = []
    for key in zip(*np.where(proposals>=0)):
        assert full[key]!=base[key]
        def votes(context):
            return compare(context,base,key,full[key],roles,obs,y,skip)
        solo, joint = votes(base),votes(full)
        assert supported(solo)
        if not supported(joint):
            revised[key] = base[key]
        traces.append(dict(key=list(map(int,key)),solo=solo,joint=joint,keep=supported(joint)))
    for entry in traces:
        key = tuple(entry['key'])
        entry['final'] = compare(revised,base,key,full[key],roles,obs,y,skip)
    return full,revised,traces


def evaluate(seed):
    src = ROOT/'trajectory_1442/results'
    pre = read(src/f'{seed}.json.gz')
    end = read(src/f'end-{seed}.json.gz')
    archived = read(ROOT/f'peers_1444/results/{seed}.json.gz')
    assert pre['seed']==end['seed']==archived['seed']==seed
    bank = np.array(read(ROOT/'stateonly_1420/results/fit.json')['models'][pre['weights']]['bank'])
    truth = scenario(seed)[1]
    code = labels(seed+500000)
    pool = candidates(seed)
    random = tuple(x[:96,0] for x in candidates(seed+3210000))
    room,a,b = [np.array(pre[k]) for k in ('affected','first','second')]
    result = {}
    for j,arm in enumerate(ARMS):
        result[arm] = {}
        state = pre['record']['states'][-1][j]
        slots = np.array([[[tab[h].index(s) for s in names[h][:4]] for h in range(3)]
                          for tab,names in zip(state['names'],code,strict=True)]).transpose(1,0,2)
        def reorder(values):
            return ordered(values.reshape(16,4,2,4),slots).reshape(16,4,8)
        target = truth.copy()
        if arm.startswith(('swap','alias')):
            target[LANES,room,4+a]=truth[LANES,room,4+b]
            if arm.startswith('swap'):
                target[LANES,room,4+b]=truth[LANES,room,4+a]
        old = reorder((bank@state['matrix']).argmax(-1))
        picks = np.array(pre['record']['picks'])[192:,j]
        retry = tuple(x[np.arange(192,288)[:,None],picks,LANES] for x in pool)
        for stream,(r,x) in [('retry',retry),('random',random)]:
            ref = archived['results'][arm][stream]
            ev = ref['evidence']
            new = end['results'][arm][stream]['state']
            base = reorder((bank@((np.array(state['matrix'])+new['matrix'])/2)).argmax(-1))
            proposals = reorder(np.array(ev['decisions']['peers']))
            y = np.array(pre['results'][arm][stream])
            full,final,rows = revise(base,proposals,np.array(ev['discard'][1]),r,x,y)
            for row in rows:
                i,g,k = key = tuple(row['key'])
                local = (i,int(slots[0,i,g]),int(slots[2 if k<4 else 1,i,k%4]+4*(k>=4)))
                row['local'] = local
                assert row['solo']==np.array(ev['gain'][1][i][local[1]][local[2]])[:,full[key]].tolist()
                row['kind'] = 'damaged' if target[key]==base[key] else ('fixed' if target[key]==full[key] else 'other')
            reported = ref['scores']['peers']
            for kind in ('damaged','fixed','other'):
                assert sum(row['kind']==kind for row in rows)==reported[kind]
            scores = {}
            for name,addr in [('old',old),('avg',base),('peers',full),('conditional',final)]:
                good,correct = masks(addr.reshape(16,4,2,4),target.reshape(16,4,2,4))
                if name=='old':
                    original = correct
                if name=='avg':
                    mean = correct
                stats = dict(pairs=int(correct.sum()),focus=int(correct[LANES,room].sum()),bad=int((~good).sum()),
                             gain=int((correct&~original).sum()),loss=int((original&~correct).sum()))
                if name!='conditional':
                    assert all(ref['scores'][name][k]==v for k,v in stats.items())
                if name in ('peers','conditional'):
                    stats.update(vs_gain=int((correct&~mean).sum()),vs_loss=int((mean&~correct).sum()))
                    if name=='peers':
                        assert all(reported[k]==v for k,v in stats.items())
                scores[name] = stats
            result[arm][stream] = dict(scores=scores,changes=rows)
    return result


def summarize(worlds,stream):
    groups = [arm[stream] for world in worlds.values() for arm in world.values()]
    rows = [r for g in groups for r in g['changes']]
    counts = Counter({'proposals':len(rows),'changed_votes':sum(r['solo']!=r['joint'] for r in rows)})
    for r in rows:
        counts[('kept_' if r['keep'] else 'removed_')+r['kind']]+=1
        if r['keep']!=supported(r['final']):
            counts['unstable' if r['keep'] else 'requalified']+=1
    scores = {}
    for name in ('old','avg','peers','conditional'):
        scores[name] = {k:sum(g['scores'][name][k] for g in groups) for k in groups[0]['scores'][name]}
    return dict(counts=dict(counts),scores=scores)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    worlds = {str(s):evaluate(s) for s in SEEDS}
    stats = {s:summarize(worlds,s) for s in ('retry','random')}
    checks = dict(removes_damage=any(g['counts'].get('removed_damaged',0)>0 for g in stats.values()),
                  retains_fixes=all(not g['counts'].get('removed_fixed') for g in stats.values()),
                  retains_answers=all(g['scores']['conditional']['loss']==0 for g in stats.values()),
                  stable=all(not g['counts'].get('unstable') for g in stats.values()))
    data = dict(worlds=worlds,summary=stats,checks=checks)
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True)
    path = dest/'diagnosis.json'
    packed = (json.dumps(data,sort_keys=True,indent=2)+'\n').encode()
    if not path.exists():
        path.write_bytes(packed)
    assert path.read_bytes()==packed
    print(stats,checks)
