"""Rebuild randomized evidence, per-candidate scores and generator odds separately."""
from pathlib import Path
from itertools import combinations
import math
import sys
import numpy as np
from train import ROOT,read,fit_model,fingerprint


def dataset():
    rng=np.random.default_rng(761334)
    for k in (6,8):
        n=3*k
        for i in range(48):
            vocab=rng.permutation(1000)[:k].tolist()
            old=[int(j)%k for j in rng.permutation(n)]
            shown=rng.permutation(n)[:n//2].tolist()
            person=[int((y+r)%k) for y,r in zip(old,rng.integers(1,k,n))]
            rule=[int((j+v)%k) for j,v in enumerate(rng.integers(1,k,k))]
            sparse=rng.random(n)<.2
            chosen={j for j,v in enumerate(rng.permutation(k)) if v<k//2}
            for c in ('stable','sparse','shared','private','block'):
                target=[]
                for j,y in enumerate(old):
                    v=y
                    if c=='private' or (c=='sparse' and sparse[j]):
                        v=person[j]
                    if c=='shared' or (c=='block' and y in chosen):
                        v=rule[y]
                    target.append(vocab[v])
                first=[vocab[y] for y in old]
                latest={j:target[j] for j in shown}
                assert len(set(first))==k and len(latest)==n//2
                yield f'{k}/{c}/{i}',first,latest,target


def neural(first,latest,params,saved):
    w,v=params
    labels=sorted(set(first))
    retained=sum(y==first[i] for i,y in latest.items())
    pairs=[latest[j]==latest[r] for j,r in combinations(latest,2) if first[j]==first[r]]
    results=[]
    for i,s in enumerate(first):
        peers=[y for j,y in latest.items() if first[j]==s]
        scores=[]
        for y in labels:
            counts=[len(peers),peers.count(y),len(latest),retained,len(latest)-retained,
                    sum(pairs),len(pairs)-sum(pairs)]
            x=[1.,float(y==s),float(y==latest.get(i)),float(i in latest)]+[math.log1p(k) for k in counts]
            scores.append(float(v@np.tanh(w.T@np.array(x))))
        p=np.exp(np.array(scores)-max(scores))
        p/=p.sum()
        assert np.max(abs(p-1e-7*np.array(saved['p'][i])))<5.001e-8
        results.append(next((y for prob,y in zip(p,labels) if prob>=.75-1e-12),-1))
    assert results==saved['actions']
    return results


def density(first,latest,kind):
    k=len(set(first))
    known={}
    value=1.
    for i,y in latest.items():
        x=first[i]
        if kind==0:
            value*=x==y
        elif kind==1:
            value*=.8 if x==y else .2/(k-1)
        elif kind==2:
            if y==x:
                return 0.
            if x in known:
                value*=known[x]==y
            else:
                known[x]=y
                value/=k-1
        else:
            value*=0 if y==x else 1/(k-1)
    return value


def baselines(first,latest):
    out={'frozen':first,'pool':[],'patch':[],'propagate':[],'latest':[],'bayes':[]}
    for i,y in enumerate(first):
        peers=[latest[j] for j in latest if first[j]==y]
        out['pool'].append(y if i not in latest or latest[i]==y else -1)
        out['patch'].append(latest.get(i,y))
        out['latest'].append(latest.get(i,-1))
        out['propagate'].append(latest.get(i,peers[0] if len(set(peers))==1 else y))
        if i in latest:
            out['bayes'].append(latest[i])
        else:
            scores={z:sum(density(first,{**latest,i:z},kind) for kind in range(4)) for z in set(first)}
            total=sum(scores.values())
            out['bayes'].append(next((z for z,p in scores.items() if p/total>=.75-1e-12),-1))
    return out


def audit(root):
    assert read(root/'fit.json')==dict(seed=761334,count=48,widths=[6,8])
    rows=read(root/'decisions.json.gz')
    assert len(rows)==960
    groups={}
    checks={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        params,trace=fit_model(int(seed))
        assert trace==raw['trace'] and len(raw['records'])==480
        for key,first,latest,gold in dataset():
            rec=raw['records'][key]
            snap=rec['state']
            slots=[[[i,0],y] for i,y in enumerate(first)]+[[[i,1],y] for i,y in latest.items()]
            assert fingerprint(snap['body'])==snap['checksum']
            assert snap['body']==dict(d=2,version=len(slots),slots=slots)
            neural(first,{},params,rec['prior'])
            out=baselines(first,latest)
            out['learned']=neural(first,latest,params,rec['full'])
            seen=[i in latest for i in range(len(first))]
            assert rows[seed+'/'+key]==dict(gold=gold,methods=out,seen=seen)
            moved={i for i,y in enumerate(first) if y!=gold[i]}
            for stage,ids in [('held',set(range(len(first)))-set(latest)),('seen',set(latest))]:
                group=groups.setdefault(seed+'/'+key.rsplit('/',1)[0]+'/'+stage,{})
                for name,ans in out.items():
                    ok={i for i in ids if ans[i]==gold[i]}
                    miss={i for i in ids if ans[i]<0}
                    bad=ids-ok-miss
                    metrics=dict(n=len(ids),correct=len(ok),wrong=len(bad),defer=len(miss),
                        cost=len(miss)+4*len(bad),moved=len(ids&moved),fix=len(moved&ok),
                        decline=len(moved&miss),stale=sum(ans[i]==first[i] for i in bad),loss=len(ids-moved-ok))
                    z=group.setdefault(name,{})
                    for k,num in metrics.items():
                        z[k]=z.get(k,0)+num
        for width in ('6','8'):
            pref=seed+'/'+width+'/'
            costs={}
            tested=direct=right=0
            for case in ('stable','sparse','shared','private','block'):
                key=pref+case+'/'
                g=groups[key+'held']
                z=g['learned']
                checks[key+'error']=z['wrong']/z['n']<=.05
                if case=='stable':
                    checks[key+'keep']=z['wrong']==0 and z['correct']/z['n']>=.99
                if case=='shared':
                    checks[key+'fix']=z['fix']/z['moved']>=.60
                if case=='block':
                    checks[key+'cost']=z['cost']<z['n'] and z['cost']<g['frozen']['cost']
                else:
                    tested+=z['n']
                    for name,metrics in g.items():
                        costs[name]=costs.get(name,0)+metrics['cost']
                direct+=groups[key+'seen']['learned']['n']
                right+=groups[key+'seen']['learned']['correct']
            checks[pref+'direct']=right/direct>=.99
            checks[pref+'prior']=(costs['learned']-costs['bayes'])/tested<=.03
            checks[pref+'simple']=costs['learned']<min(costs[m] for m in costs if m not in ('learned','bayes'))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Reconstructed evidence, both neural reads, direct fixes and prior predictions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
