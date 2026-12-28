"""Rebuild evidence, per-candidate scores and calibration separately."""
from pathlib import Path
from itertools import combinations
import math
import sys
import numpy as np
from train import ROOT,read,fit_model,fingerprint


def dataset(seed,widths):
    rng=np.random.default_rng(seed)
    for k in widths:
        n=3*k
        for i in range(64):
            vocab=rng.permutation(1000)[:k].tolist()
            old=[int(j)%k for j in rng.permutation(n)]
            shown=rng.permutation(n)[:n//2].tolist()
            person=[int((y+r)%k) for y,r in zip(old,rng.integers(1,k,n))]
            rule=[int((j+v)%k) for j,v in enumerate(rng.integers(1,k,k))]
            a,b,c=rng.random(n),rng.random(k),rng.random(k)
            for p in (0,20,50,100):
                for r in ((0,) if p==0 else (0,50,100)):
                    gold=[]
                    for j,x in enumerate(old):
                        if c[x]<r/100:
                            y=rule[x] if b[x]<p/100 else x
                        else:
                            y=person[j] if a[j]<p/100 else x
                        gold.append(vocab[y])
                    first=[vocab[x] for x in old]
                    latest={j:gold[j] for j in shown}
                    yield f'{k}/{p}-{r}/{i}',first,latest,gold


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
        if saved is not None:
            assert np.max(abs(p-1e-7*np.array(saved[i])))<5.001e-8
        quantized=[round(v*1e7) for v in p]
        best=max(quantized)
        results.append((labels[quantized.index(best)],best))
    return results


def calibration(models,locked):
    grid=[int(c*10000) for c in (750,800,850,900,925,950,975,990,995,999,1010)]
    groups={name:{} for name in models}
    for key,old,new,gold in dataset(861335,[6]):
        for name,w in models.items():
            group=groups[name].setdefault(key.split('/')[1],[[0,0] for _ in grid])
            for i,(y,conf) in enumerate(neural(old,new,w,None)):
                if i in new:
                    continue
                for j,t in enumerate(grid):
                    if conf>=t:
                        group[j][int(y!=gold[i])]+=1
    for name,conditions in groups.items():
        choices=[]
        for i,t in enumerate(grid):
            pairs=[g[i] for g in conditions.values()]
            if max(b for a,b in pairs)/576<=.03:
                choices.append((sum(a for a,b in pairs),-sum(b for a,b in pairs),t))
        assert locked[name]==dict(cut=max(choices)[2],counts=conditions)


def baseline(first,latest,ids,case):
    rate,mix=[int(v)*.01 for v in case.split('-')]
    vocab=set(first)
    result=dict(copy=[],vote=[],informed=[])
    for i in ids:
        prior=first[i]
        obs=[y for j,y in latest.items() if first[j]==prior]
        result['copy'].append(prior)
        result['vote'].append(obs[0] if len(set(obs))==1 else -1)
        def evidence(seq):
            def prob(y):
                return 1-rate if y==prior else rate/(len(vocab)-1)
            same=prob(seq[0]) if len(set(seq))==1 else 0.
            return mix*same+(1-mix)*math.prod(map(prob,seq))
        masses={y:evidence(obs+[y]) for y in vocab}
        total=sum(masses.values())
        result['informed'].append(next((y for y,v in masses.items() if v/total>=.95-1e-12),-1))
    return result


def audit(root):
    fit=read(root/'fit.json')
    assert fit['test']==dict(seed=761335,count=64,widths=[6,8])
    rows=read(root/'decisions.json.gz')
    assert len(rows)==2560
    groups={}
    checks={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        models,trace=fit_model(int(seed))
        assert trace==raw['trace'] and len(raw['records'])==1280
        calibration(models,fit['frozen'][seed])
        for key,first,latest,gold in dataset(761335,[6,8]):
            rec=raw['records'][key]
            snap=rec['state']
            slots=[[[i,0],y] for i,y in enumerate(first)]+[[[i,1],y] for i,y in latest.items()]
            assert fingerprint(snap['body'])==snap['checksum']
            assert snap['body']==dict(d=2,version=len(slots),slots=slots)
            ids=sorted(set(range(len(first)))-set(latest))
            methods=baseline(first,latest,ids,key.split('/')[1])
            for m,params in models.items():
                neural(first,{},params,rec['prior'][m])
                results=neural(first,latest,params,rec['full'][m])
                for suffix,t in [('',fit['frozen'][seed][m]['cut']),('75',7500000),('95',9500000)]:
                    methods[m+suffix]=[results[i][0] if results[i][1]>=t else -1 for i in ids]
            target=[gold[i] for i in ids]
            assert rows[seed+'/'+key]==dict(gold=target,methods=methods)
            moved={j for j,v in enumerate(target) if methods['copy'][j]!=v}
            group=groups.setdefault(seed+'/'+key.rsplit('/',1)[0],{})
            for name,ans in methods.items():
                ok={j for j,y in enumerate(target) if ans[j]==y}
                miss={j for j,v in enumerate(ans) if v==-1}
                all_ids=set(range(len(ids)))
                bad=all_ids-ok-miss
                metrics=dict(n=len(ids),correct=len(ok),wrong=len(bad),defer=len(miss),
                    cost=len(miss)+4*len(bad),moved=len(moved),fix=len(ok&moved),loss=len(all_ids-moved-ok))
                z=group.setdefault(name,{})
                for field,value in metrics.items():
                    z[field]=z.get(field,0)+value
        for width in (6,8):
            prefix=f'{seed}/{width}/'
            relevant=[(k,g) for k,g in groups.items() if k.startswith(prefix)]
            assert len(relevant)==10
            for k,g in relevant:
                z=g['new']
                checks[k+'/error']=z['wrong']/z['n']<=.05
                if k==prefix+'0-0':
                    checks[k+'/retain']=z['correct']/z['n']>=.5
                if k==prefix+'100-100':
                    checks[k+'/fix']=z['fix']/z['n']>=.5
            right=sum(g['new']['correct'] for k,g in relevant)
            checks[prefix+'coverage']=right/(64*width*15)>=.2
            checks[prefix+'gain']=right>sum(g['old']['correct'] for k,g in relevant)
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Rebuilt cuts, paired test draws, probabilities, decisions, and checks.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
