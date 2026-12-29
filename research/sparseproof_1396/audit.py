"""Independently enumerate candidate rows and eliminate them by visible evidence."""
from collections import Counter
from itertools import permutations,product
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read
from learnupdate_1395.audit import data,infer,fresh,simulate


def surviving(bank,x,l,r,y):
    candidates = bank
    cost = np.zeros(len(bank),int)
    for j,labels in enumerate(y):
        for a,label in enumerate(labels):
            if label<0:
                continue
            v = x[j,a]
            directions = v[candidates[:,5+a]]
            fact = np.where(directions==0,l[j,a],r[j,a])
            ans = v[candidates[np.arange(len(cost)),fact]]
            cost += ans!=label
            ok = cost<2
            if not ok.all():
                candidates,cost = candidates[ok],cost[ok]
    return candidates


def audit(root):
    fit = read(root/'fit.json')
    frozen = read(ROOT.parent/'learnupdate_1395/results/fit.json')
    assert fit==dict(theta=frozen['theta'],init=frozen['trace'][0]['theta'])
    bank = np.array([a+b for a,b in product(permutations(range(5)),permutations(range(5,10)))])
    assert bank.shape==(14400,10)
    expected,groups,checks = {},{},{}
    for seed in (282000,283000):
        raw = read(root/f'{seed}.json.gz')
        assert raw['seed']==seed and len(raw['results'])==12
        totals = {}
        for b in range(4):
            key = 13961000+seed+100*b
            truth,x,l,r,y,changed = data(key,5)
            hidden = np.random.default_rng(key+70000).integers(0,3,(16,24,5))==0
            obs = changed.copy()
            obs[hidden & (y==changed)] = -1
            solve = fresh(key,5)
            gold = solve(truth)
            for k in (5,8,11):
                f,o = infer(np.array(fit['theta']),x[:,:k],l[:,:k],r[:,:k],obs[:,:k])
                record = raw['results'][f'{b}/{k}']
                # Independent summation order can change which tied maximum is returned.
                learned = np.array(record['learn']['table'])
                for scores,chosen in [(f,learned[:,:5]),(o,learned[:,5:]-5)]:
                    selected = np.take_along_axis(scores,chosen[:,:,None],axis=2)[:,:,0]
                    assert np.max(scores.max(2)-selected)<1.e-10
                menus = [surviving(bank,x[i,:k],l[i,:k],r[i,:k],obs[i,:k]) for i in range(16)]
                for method in ('learn','init','fixed','shuffle','adam'):
                    table = np.array(record[method]['table'])
                    out = solve(table)
                    assert out.tolist()==record[method]['answers']
                    for i,layout in enumerate(table):
                        labels = obs[i,:k]
                        seen = labels>=0
                        assert np.count_nonzero(seen & (y[i,:k]!=labels))==1
                        assert (menus[i]==truth[i]).all(1).any()
                        accept = int((menus[i]==layout).all(1).any())
                        same = truth[i]==layout
                        ident = int(len(menus[i])==1)
                        full = int(all(same))
                        counts = dict(seen=int(seen.sum()),options=len(menus[i]),unique=ident,
                            solved=ident*full,failed=ident*(1-full),guessed=full*(1-ident),full=full,
                            correct=full,wrong=accept-full,pending=1-accept,guard=ident*accept,
                            answers=int(sum(out[i]==gold[i])),fact=int(all(same[:5])),op=int(all(same[5:])))
                        expected[f'{seed}/{b}/{k}/{method}/{i}'] = counts
                        totals.setdefault(f'{k}/{method}',Counter()).update(counts)
        groups[str(seed)] = totals
        u,a,h,d,t = [totals['8/'+m] for m in ('learn','init','fixed','shuffle','adam')]
        checks[str(seed)] = dict(sufficient=u['unique']>15,safe=not u['wrong'],
            advantage=u['solved']>max(a['solved'],h['solved'],d['solved']),
            competitive=u['solved']>=t['solved'],transfer=u['answers']>max(a['answers'],h['answers']))
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(r.values()) for r in checks.values()))
    print('Verified missing observations, survivor sets, learned tables and tree answers.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
