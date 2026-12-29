"""Reconstruct evidence, query scores and stopping without running the planner."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read,examples
from learnupdate_1395.audit import data,infer,simulate


def rebuild(record,theta,late,source,fit):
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
        features = []
        for i,t in enumerate(table):
            def conflicts(m):
                labels = simulate(m,a[i],b[i],c[i])
                return int(((labels!=current[i])&(current[i]>=0)).sum())
            best = [f[i].max(1),o[i].max(1)]
            cells = [min(best[0]),min(best[1]),10-np.sum(best),int((current[i]>=0).sum()),conflicts(t)]
            for offset in (0,5):
                costs = []
                for u in range(offset,offset+5):
                    for v in range(u+1,offset+5):
                        alt = t.copy()
                        alt[u],alt[v] = t[v],t[u]
                        costs.append(conflicts(alt))
                cells.extend([min(costs),sum(z<2 for z in costs),costs.count(2)])
            features.append(cells)
        assert np.allclose(features,item['features'],rtol=0,atol=1.e-8)
        accepted = {}
        for tag,model in fit['models'].items():
            d = len(model['mean'])
            z = (np.array(item['features'])[:,:d]-model['mean'])/model['scale']
            w = model['weights']
            score = (z*w[1:]).sum(1)+w[0]
            accepted[tag] = score>fit['cuts'][tag]
        accepted.update(single=np.array(item['confidence'])>fit['cuts']['single'],
            legacy=np.array(item['confidence'])>=.995,valid=np.array(valid),
            local=np.array([row[6]+row[9]==0 for row in features]))
        accepted = {key:(mask&np.array(valid)).tolist() for key,mask in accepted.items()}
        assert accepted==item['accept']
        result.append((accepted,(table==truth).all(1)))
        if step==3:
            break
        idx = np.asarray(item['chosen'])
        assert not blocked[q,idx].any()
        if step<3:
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
        answer = (y[q,rows,idx%5]+int(late and step==0))%4
        assert answer.tolist()==item['answers']
        extra = np.full((16,1,5),-1)
        extra[q,0,idx%5] = answer
        current = np.concatenate([current,extra],1)
        a,b,c = [np.concatenate([old,src[q,rows][:,None]],1) for old,src in ((a,x),(b,l),(c,r))]
    return result



def fitting(fit):
    assert fit['theta']==read(ROOT.parent/'askbelief_1397/results/fit.json')['theta']
    keys = [set(start+100*np.arange(n)) for start,n in
            [(19800000,64),(19900000,32),(20282000,8),(20283000,8)]]
    assert len(set.union(*keys))==112
    x,y = examples(19800000,64,fit['theta'])
    z,t = examples(19900000,32,fit['theta'])
    assert fit['train']==[len(y),int(y.sum())] and fit['cal']==[len(t),int(t.sum())]
    for name,m in fit['models'].items():
        d = len(m['mean'])
        assert np.allclose(x[:,:d].mean(0),m['mean'])
        assert np.allclose(np.maximum(x[:,:d].std(0),1.e-6),m['scale'])
        w = np.array(m['weights'])
        a = np.c_[np.ones(len(y)),(x[:,:d]-m['mean'])/m['scale']]
        p = 1/(1+np.exp(-np.clip(a@w,-40,40)))
        assert np.max(abs((a*(p-y)[:,None]).sum(0)+.1*w))<1.e-4
        negatives = (z[t==0,:d]-m['mean'])/m['scale']
        assert abs(max(negatives@w[1:]+w[0])-fit['cuts'][name])<1.e-8
    assert fit['cuts']['single']==max(min(row[:2]) for row in z[t==0])


def audit(root):
    fit = read(root/'fit.json')
    fitting(fit)
    expected,groups,checks = {},{},{}
    for seed in (282000,283000):
        raw = read(root/f'{seed}.json.gz')
        assert raw['seed']==seed and len(raw['results'])==8
        totals = {}
        for batch,panel in enumerate(raw['results']):
            key = 20000000+seed+100*batch
            truth,x,l,r,y,bad = data(key,5)
            hide = np.random.default_rng(key+70000).integers(0,3,(16,24,5))==0
            for case in ('early','late'):
                obs = (bad if case=='early' else y).copy()
                obs[hide & (y==bad)] = -1
                trace = rebuild(panel[case],np.array(fit['theta']),case=='late',(truth,x,l,r,y,obs[:,:5]),fit)
                for mode in ('learn','bare','single','legacy','local','valid'):
                    for i in range(16):
                        end = 0
                        for limit in range(4):
                            if limit and not trace[end][0][mode][i]:
                                end += 1
                            take = trace[end][0][mode][i]
                            good = bool(trace[end][1][i])
                            row = dict(asked=end,correct=int(good and take),wrong=int(take and not good),
                                full=int(good),missed=int(good and not take),early=int(not good and end<limit),
                                pending=int(not take),queried=int(end!=0))
                            expected[f'{seed}/{batch}/{case}/{mode}/{limit}/{i}'] = row
                            totals.setdefault(f'{case}/{mode}/{limit}',Counter()).update(row)
        groups[str(seed)] = totals
        a,u,m,c = [totals['early/'+tag+'/3'] for tag in ('learn','single','legacy','local')]
        checks[str(seed)] = dict(sufficient=a['correct']>111,safe=not a['wrong'],budget=a['asked']<321,
            better=a['correct']>max(u['correct'],m['correct']),
            beats_local=a['wrong']<c['wrong'] or (a['wrong']==c['wrong'] and a['correct']>c['correct']),
            shifted=not totals['late/learn/3']['wrong'])
    assert read(root/'decisions.json.gz')==expected
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))
    print('Checked fitting residuals, independent schedules, features, stops and scores.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
