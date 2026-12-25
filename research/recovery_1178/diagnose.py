"""Post-hoc replay. Window starts are used by the experimenter, never by the primary agent."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import run1178 as run
import numpy as np


def trajectories(worlds,events,weights,arm,mode):
    n = len(worlds)
    length = 10 if arm=='return' else 18
    start = np.array([w['cut'] for w in worlds])+(10 if arm=='return' else 0)
    rows = np.arange(n)
    labels = np.array([s['reports'] for s in worlds])
    group = np.array([s['groups'] for s in worlds])
    truth = np.array([s['truth'] for s in worlds])
    order = np.array([s['order'] for s in worlds])
    history = np.array([e[3] for e in events])
    asks = np.array([e[0] for e in events])
    replies = np.array([e[1] for e in events])
    h = history[rows,start]/7.5-1
    if mode=='reset':
        h.fill(1/15)
    totals,brief = [],[]
    for d in range(length):
        t = start+d
        true_group = group[rows,t+4]
        same = true_group[:,run.LEFT]==true_group[:,run.RIGHT]
        costs = run.costs(h,weights)
        # Per world compare each of the 3 actual pairs against all 12 unrelated ones.
        diff = costs[same].reshape(n,3,1)-costs[~same].reshape(n,1,12)
        rank = (2*(diff>0)+(diff==0)).sum((1,2))
        q = run.choose(costs,order[rows,t])
        observed = labels[rows[:,None],t[:,None]+4,q]
        chosen_groups = np.take_along_axis(true_group,q,axis=1)
        duplicate = (np.diff(np.sort(chosen_groups,axis=1),axis=1)==0).any(1)
        wrong = (observed.sum(1)>1)!=truth[rows,t]
        old_error = (replies[rows,t].sum(1)>1)!=truth[rows,t]
        new_set = (np.sort(asks[rows,t],axis=1)!=np.sort(q,axis=1)).any(1)
        values = np.column_stack((wrong,duplicate,rank,new_set,wrong&~old_error,~wrong&old_error))
        totals.append(values)
        visible = np.full((n,6),-1)
        visible[rows[:,None],q] = observed
        a,b = visible[:,run.LEFT],visible[:,run.RIGHT]
        obs = np.where((a>=0)&(b>=0),a==b,-1)
        if mode=='blank':
            obs.fill(-1)
        if mode!='hold':
            h = run.tick(h,obs,weights)
        if mode=='original':
            assert np.array_equal(q,asks[rows,t]) and np.array_equal(observed,replies[rows,t])
            assert np.array_equal(np.rint((h+1)*7.5),history[rows,t+1])
            for i in np.flatnonzero(wrong):
                label = 'false_accept' if not truth[i,t[i]] else 'miss'
                if not any(v['kind']==label for v in brief):
                    brief.append(dict(kind=label,seed=worlds[i]['seed'],index=int(t[i]),elapsed=d,
                                      sources=q[i].tolist(),groups=chosen_groups[i].tolist(),votes=observed[i].tolist()))
    raw = np.stack(totals,axis=1)
    return raw,brief


def main(dest):
    report = json.loads((dest/'report.json').read_bytes())
    n = len(report['seeds'])
    result = {}
    with gzip.open(dest/'events.jsonl.gz','rt') as stream:
        for arm in run.ARMS:
            sample = [json.loads(next(stream)) for _ in range(n)]
            worlds,events = zip(*sample)
            assert all(w['arm']==arm for w in worlds)
            for mode in ('original','hold','blank','reset'):
                run.guard()
                scores,examples = trajectories(worlds,[e['graph'] for e in events],report['fit']['graph']['weights'],arm,mode)
                if mode=='original':
                    ref = scores[:,:,0].sum(1)
                    if arm!='stable':
                        assert ref.sum()==report['totals'][arm+'/graph'][2]
                delta = scores[:,:,0].sum(1)-ref
                draws = np.random.default_rng(1178).integers(n,size=(5000,n))
                info = dict(totals=scores.sum((0,1)).tolist(),by_step=scores.sum(0).tolist(),examples=examples,
                            ci=np.quantile(delta[draws].mean(1),[.025,.975]).tolist())
                result[arm+'/'+mode] = info
                print(arm,mode,info['totals'],info['ci'])
    run.prev.save(dest/'diagnosis.json',dict(results=result,source=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main(Path(sys.argv[1]))
