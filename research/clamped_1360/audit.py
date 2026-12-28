"""Sum every deterministic transition table under independent and joint measures."""
from pathlib import Path
from collections import Counter
import sys
import math
import numpy as np
from train import ROOT,read
from factorlearn_1358.audit import evaluate_edges,FIXED,world,allowed,design
NAMES=['trained','project','inside','fixed','local','veto','force','joint','certain']


def sig(x):
    return 1/(1+math.exp(-max(-24,min(24,x))))


def locked_edges(factors,size,h,theta,local):
    n=2*size
    msg=[[0.]*n for _ in h]
    for t in range(4):
        total=list(map(sum,zip(*msg)))
        updates=[]
        for label,old in zip(h,msg):
            prob=[sig(a-b) for a,b in zip(total,old)]
            prob=[v if v!=.5 else p for v,p in zip(local,prob)]
            odds=[[.01,.01] for _ in range(n)]
            for edges in factors[label]:
                mass=math.prod(prob[i] if y else 1-prob[i] for i,y in edges.items())
                for j,pair in enumerate(odds):
                    if j in edges:
                        y=edges[j]
                        pair[y]+=math.prod(prob[k] if v else 1-prob[k] for k,v in edges.items() if k!=j)
                    else:
                        pair[0]+=mass
                        pair[1]+=mass
            updates.append([theta[t]*(math.log(b)-math.log(a))+(theta[t+3]*v if t else 0)
                            for (a,b),v in zip(odds,old)])
        msg=updates
    return [v if v!=.5 else sig(sum(col)) for v,col in zip(local,zip(*msg))]


def check_stats(r,truth,v,joint,mode,forced):
    hard=mode=='certain'
    actions=[]
    stats=Counter()
    for y,x,z,f in zip(truth,v,joint,forced,strict=True):
        known=z==0 or z==1000000
        guess=(1 if x>500000 else 0) if abs(x-500000)>=(500000 if hard else 250000) else -1
        if mode=='veto' and f is not None and guess!=f:
            guess=-1
        ref=-1 if 250000<z<750000 else int(z>500000)
        actions.append(guess)
        stats['different']+=int(guess!=ref)
        stats['actual']+=(1000000*y-x)**2
        stats['deviation']+=(x-z)**2
        stats['missed']+=int(known and guess<0)
        stats['knownError']+=int(known and guess>=0 and guess!=y)
        stats['uncertain']+=int(not known and guess>=0)
        stats['skip']+=int(guess<0)
        stats['correct']+=int(guess==y)
        stats['wrong']+=int(guess>=0 and guess!=y)
        stats['cost']+=0 if guess==y else 1 if guess==-1 else 4
    assert r==dict(stats,actions=actions)
    return stats


def audit(root):
    cfg=read(root/'fit.json')
    assert cfg==dict(test=7761600,lengths=list(range(12,28)),sizes=[3,5],regression=[12,13,21,23])
    docs=read(root/'score.json')
    rows=read(root/'decisions.json.gz')
    assert len(rows)==770
    groups={}
    checks={}
    seeds=('282000','283000')
    upstream=ROOT.parent/'factorlearn_1358/results'
    saved={s:read(upstream/(s+'.json.gz')) for s in seeds}
    raw={s:read(root/(s+'.json.gz')) for s in seeds}
    train=[i for i in range(64) if len(set((i%4,i//4%4,i//16)))<3]
    for size in (3,5):
        rng=np.random.default_rng(7761600+size)
        rules,bank,paths,masks,trace=world(size)
        bits=np.array(rules)
        factors={}
        for key,clusters in paths.items():
            q=bank[key[0]]
            factors[key]=[]
            for mask in clusters:
                states=(q[0],)+trace(rules[mask.bit_length()-1],q)
                factors[key].append({2*j+x:y for j,x,y in zip(q[1],states[:-1],states[1:],strict=True)})
        probes=list(range(len(bank),len(bank)+2*size))
        for j,q in enumerate(probes):
            factors[q,1]=[{j:1}]
        if size==5:
            old=[p for p,_,_,_ in design(5761580,False,5,train)]
            people=rng.choice([i for i in range(1024) if i not in old],96,replace=False).tolist()
            assert not set(people).intersection(old) and len(set(people))==96
            replay=np.random.default_rng(6761595)
            for _ in range(80):
                reg=[(int(replay.integers(2)),replay.integers(5,size=n).tolist()) for n in range(12,28)]
            people.append(old[79])
        else:
            people=sorted(set(range(64))-set(train))*4
        for i,p in enumerate(people):
            if i==96:
                seq=[reg[j] for j in [0,1,9,11]]
            else:
                panel=rng.choice(len(bank),1+8*(3 if size==3 else 6),replace=False).tolist()
                seq=[(int(rng.integers(2)),rng.integers(size,size=n).tolist()) for n in range(12,28)]
            outcomes=np.asarray([[trace(rule,q)[-1] for rule in rules] for q in seq])
            truth=outcomes[:,p].tolist()
            for mode in (('regression',) if i==96 else ('fixed','random')):
                tag='regression' if i==96 else f'{size}/{mode}/{i}'
                def obs(j):
                    return j,trace(rules[p],bank[j])[-1]
                if i==96:
                    hist=list(map(obs,[291,80,105,215,268,126,110]))
                    assert [y for j,y in hist]==[1,1,0,1,0,0,0] and truth==[1,0,0,1]
                else:
                    hist=[obs(panel[0])]
                    for start in range(1,len(panel),8):
                        menu=panel[start:start+8]
                        if mode=='random':
                            pick=menu[0]
                        else:
                            v=evaluate_edges(factors,size,hist,menu,FIXED)
                            pick=min(zip(menu,v),key=lambda a:abs(round(a[1]*1e6)-500000))[0]
                        hist.append(obs(pick))
                ids,answers=map(list,zip(*hist))
                keep=[n for n,rule in enumerate(rules) if all(trace(rule,bank[j])[-1]==y for j,y in hist)]
                assert keep and p in keep
                joint=outcomes[:,keep].mean(1)
                local=[sum(v)/len(v) for v in allowed(hist,bank,paths,masks)]
                valid=np.all((bits==local)|(np.array(local)==.5),axis=1)
                assert valid[keep].all()
                forced=[int(v[0]) if v.min()==v.max() else None for v in outcomes[:,valid]]
                for s in seeds:
                    k=s+'/'+tag
                    case=raw[s][tag]
                    assert case['ids']==ids and case['ys']==answers and case['possible']==len(keep)
                    assert case['truth']==truth and case['forced']==forced
                    params=saved[s]['learned']['params']
                    base=evaluate_edges(factors,size,hist,probes,params)
                    probs=np.array([base,[x if v==.5 else v for x,v in zip(base,local)],
                                locked_edges(factors,size,hist,params,local),
                                locked_edges(factors,size,hist,FIXED,local),local])
                    assert np.allclose(probs,case['probs'],rtol=0,atol=1e-10)
                    weights=np.prod(np.where(bits[None],probs[:,None],1-probs[:,None]),axis=2)
                    assert np.allclose(weights.sum(1),1,rtol=0,atol=1e-12)
                    assert (weights[:,keep]>0).all() and not weights[1:,~valid].any()
                    support=weights[:,keep].sum(1)
                    assert np.allclose(support,case['support'],rtol=0,atol=1e-10)
                    assert rows[k]['support']==dict(zip(NAMES[:5],case['support']))
                    reference=dict(zip(NAMES[:5],weights@outcomes.T))
                    reference['joint']=joint
                    reference['force']=[x if f is None else f for x,f in zip(reference['trained'],forced)]
                    values=case['forecasts']
                    assert set(reference)==set(values)
                    for m,v in reference.items():
                        assert len(values[m])==len(seq) and all(type(z) is int and 0<=z<=1000000 and
                            abs(z-a*1e6)<=.500001 for z,a in zip(values[m],v))
                    known=sum(v in (0,1) for v in joint)
                    assert rows[k]['known']==known and set(rows[k]['methods'])==set(NAMES)
                    stats={}
                    for m in NAMES:
                        v=values['trained' if m=='veto' else 'joint' if m=='certain' else m]
                        stats[m]=check_stats(rows[k]['methods'][m],truth,v,values['joint'],m,forced)
                    if i==96:
                        prior=read(ROOT.parent/'longread_1359/results'/(s+'.json.gz'))['5/random/79']
                        assert values['trained']==[prior['forecasts']['trained'][j] for j in [0,1,9,11]]
                        checks[s+'/regression']=stats['trained']['knownError']==4 and stats['inside']['correct']==4
                        continue
                    group=groups.setdefault(f'{s}/{size}/{mode}',dict(known=0,methods={m:Counter() for m in NAMES},
                                            support=Counter()))
                    group['known']+=int(known)
                    group['support'].update(rows[k]['support'])
                    for m in NAMES:
                        group['methods'][m].update(stats[m])
    for size in (3,5):
        for mode in ('fixed','random'):
            label=f'{size}/{mode}'
            totals=Counter()
            for s in seeds:
                key=s+'/'+label
                r=groups[key]['methods']
                for m in NAMES[:5]:
                    groups[key]['support'][m]/=96
                for m in ['trained','veto','force','project','fixed','local']:
                    checks[key+'/'+m]=r[m]['cost']>=r['inside']['cost']
                checks[key+'/known']=r['inside']['knownError']==0
                for metric in ['cost','actual']:
                    totals[metric]+=r['trained'][metric]-r['inside'][metric]
            for metric in ['cost','actual']:
                checks[label+'/'+metric]=totals[metric]>0
    assert docs==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified locked probabilities, support, vetoes and regression.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
