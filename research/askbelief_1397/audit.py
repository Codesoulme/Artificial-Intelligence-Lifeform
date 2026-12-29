"""Reconstruct evidence, query scores and stopping without running the planner."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read
from learnupdate_1395.audit import data,infer,simulate


def rebuild(record,theta,random,source,orders):
    truth,x,l,r,y,obs = source
    q = np.arange(16)
    blocked = np.zeros((16,95),bool)
    a,b,c = x[:,:5],l[:,:5],r[:,:5]
    current = obs.copy()
    result = []
    assert len(record)==4
    for step,item in enumerate(record):
        f,o = infer(theta,a,b,c,current)
        table = np.array(item['table'])
        for p,sel in ((f,table[:,:5]),(o,table[:,5:]-5)):
            assert (sel>=0).all() and (sel<5).all()
            assert (p.max(2)-p[q[:,None],np.arange(5),sel]).max()<1.e-9
        confidence = np.minimum(f.max(2).min(1),o.max(2).min(1))
        assert np.allclose(confidence,item['confidence'],rtol=0,atol=1.e-9)
        valid = []
        for i,t in enumerate(table):
            pred = simulate(t,a[i],b[i],c[i])
            errors = np.count_nonzero((current[i]>=0)&(current[i]!=pred))
            valid.append(len(set(t))==10 and errors<2)
        assert valid==item['valid']
        result.append((np.asarray(valid),np.asarray(valid)&(confidence>=.995),(table==truth).all(1)))
        if step==3:
            break
        idx = np.asarray(item['chosen'])
        assert not blocked[q,idx].any()
        if random:
            assert np.array_equal(idx,orders[:,step])
        else:
            # Sum the probabilities of the two paths separately for each possible answer.
            prob = np.einsum('bij,btij->bti',o,x[:,5:,:,5:])
            gini = np.ones_like(prob)
            for val in range(4):
                hit = x[:,5:,:,:5]==val
                mass = np.zeros_like(prob)
                for fact,weight in ((l[:,5:],1-prob),(r[:,5:],prob)):
                    mass += weight*np.einsum('btij,btij->bti',f[q[:,None,None],fact],hit)
                gini -= mass*mass
            rank = np.round(gini.reshape(16,95),10)
            rank[blocked] = -1
            assert (rank.max(1)-rank[q,idx]).max()<2.e-9
            # Check first equal maximizer unless a recomputed value crosses a rounding boundary.
            first = rank.argmax(1)
            for j in np.where(first!=idx)[0]:
                assert abs(gini.reshape(16,95)[j,first[j]]-gini.reshape(16,95)[j,idx[j]])<2.e-9
        blocked[q,idx] = True
        rows = idx//5+5
        answer = y[q,rows,idx%5]
        assert answer.tolist()==item['answers']
        extra = np.full((16,1,5),-1)
        extra[q,0,idx%5] = answer
        current = np.concatenate([current,extra],1)
        a,b,c = [np.concatenate([old,src[q,rows][:,None]],1) for old,src in ((a,x),(b,l),(c,r))]
    return result


def audit(root):
    fit = read(root/'fit.json')
    assert fit==read(ROOT.parent/'sparseproof_1396/results/fit.json')
    expected,groups,checks = {},{},{}
    for seed in (282000,283000):
        raw = read(root/f'{seed}.json.gz')
        assert raw['seed']==seed and len(raw['results'])==8
        totals = {}
        for batch,panel in enumerate(raw['results']):
            key = 13971000+seed+100*batch
            truth,x,l,r,y,bad = data(key,5)
            hide = np.random.default_rng(key+70000).integers(0,3,(16,24,5))==0
            obs = bad.copy()
            obs[hide & (y==bad)] = -1
            orders = np.stack([np.random.default_rng(key+90000+j).permutation(95) for j in range(16)])
            for mode,theta in [('learn',fit['theta']),('fixed',[0.,0.,-9.,-9.])]:
                traces = [rebuild(panel[mode][name],np.array(theta),name=='random',
                          (truth,x,l,r,y,obs[:,:5]),orders) for name in ('active','random')]
                for i in range(16):
                    old = traces[0][0]
                    for k in range(4):
                        ends = [min([j for j,d in enumerate(t) if d[1][i]]+[k]) for t in traces]
                        for name,which,step in [('active',0,ends[0]),('random',1,ends[1]),('matched',1,ends[0])]:
                            _,approve,full = traces[which][step]
                            yes,no = int(approve[i] and full[i]),int(approve[i] and not full[i])
                            row = dict(asked=step,correct=yes,wrong=no,pending=1-yes-no,early=no*int(step<k),
                                full=int(full[i]),new=yes-int(old[1][i] and old[2][i]),
                                old_correct=int(old[0][i] and old[2][i]),old_wrong=int(old[0][i] and not old[2][i]))
                            expected[f'{seed}/{batch}/{mode}/{name}/{k}/{i}'] = row
                            totals.setdefault(f'{mode}/{name}/{k}',Counter()).update(row)
        groups[str(seed)] = totals
        a,u,m,c = [totals[tag+'/3'] for tag in ('learn/active','learn/random','learn/matched','fixed/active')]
        assert a['asked']==m['asked']
        checks[str(seed)] = dict(sufficient=a['correct']>111,safe=not a['wrong'],budget=a['asked']<321,
            advantage=a['correct']>max(u['correct'],m['correct']),competitive=a['correct']>=c['correct'])
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(r.values()) for r in checks.values()))
    print('Verified question gains, all responses, stopping and matched controls.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
