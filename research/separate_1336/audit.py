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
                    yield f'{k}/{p}-{r}/{i}',first,latest,gold,[bool(c[x]<r/100) for x in old]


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


ENV=[(0,0)]+[(p,r) for p in (.2,.5,1.) for r in (0,.5,1.)]


def mixture(old,new,ids):
    labels=sorted(set(old))
    observed={s:[] for s in labels}
    for i,y in new.items():
        observed[old[i]].append(y)
    accumulated={s:[0.]*len(labels) for s in labels}
    for p,r in ENV:
        def density(s,seq):
            def mass(y):
                return 1-p if y==s else p/(len(labels)-1)
            if not seq:
                return 1.
            linked=mass(seq[0]) if len(set(seq))==1 else 0.
            return r*linked+(1-r)*math.prod(mass(y) for y in seq)
        weights={s:density(s,z) for s,z in observed.items()}
        for s in labels:
            rest=math.prod(v for u,v in weights.items() if u!=s)
            if rest:
                for j,y in enumerate(labels):
                    accumulated[s][j]+=rest*density(s,observed[s]+[y])
    post={s:[round(round(v/sum(a)*1e7,7)) for v in a] for s,a in accumulated.items()}
    return [post[old[i]] for i in ids]


def calibration(models,locked):
    grid=[int(c*10000) for c in (750,800,850,900,925,950,975,990,995,999,1010)]
    stats={m:[[[[0,0] for _ in grid] for _ in (0,1)] for _ in ENV] for m in ('net','mix')}
    for key,old,new,gold,_ in dataset(861336,[6]):
        case=ENV.index(tuple(int(v)/100 for v in key.split('/')[1].split('-')))
        ids=sorted(set(range(len(old)))-set(new))
        labels=sorted(set(old))
        net=neural(old,new,models['net'],None)
        for i,probs in zip(ids,mixture(old,new,ids)):
            for name,(y,conf) in [('net',net[i]),('mix',(labels[probs.index(max(probs))],max(probs)))]:
                for j,t in enumerate(grid):
                    if conf>=t:
                        stats[name][case][int(y!=old[i])][j][int(y!=gold[i])]+=1
    for name,counts in stats.items():
        options=[]
        for i,u in enumerate(grid):
            for j,v in enumerate(grid):
                hits=sum(t[0][i][0]+t[1][j][0] for t in counts)
                err=[t[0][i][1]+t[1][j][1] for t in counts]
                if max(err)/576<=.03:
                    options.append((-hits,sum(err),-u,-v))
        first=min(item for item in options if item[2]==item[3])
        best=min(options)
        assert locked[name]==dict(counts=counts,one=[-first[2],-first[3]],two=[-best[2],-best[3]])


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
    assert fit['test']==dict(seed=761336,count=64,widths=[6,8])
    rows=read(root/'decisions.json.gz')
    assert len(rows)==2560
    groups={}
    checks={}
    pairs={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        models,trace=fit_model(int(seed))
        assert trace==raw['trace'] and len(raw['records'])==1280
        calibration(models,fit['frozen'][seed])
        for key,first,latest,gold,flags in dataset(761336,[6,8]):
            rec=raw['records'][key]
            snap=rec['state']
            slots=[[[i,0],y] for i,y in enumerate(first)]+[[[i,1],y] for i,y in latest.items()]
            assert fingerprint(snap['body'])==snap['checksum']
            assert snap['body']==dict(d=2,version=len(slots),slots=slots)
            ids=sorted(set(range(len(first)))-set(latest))
            methods=baseline(first,latest,ids,key.split('/')[1])
            neural(first,{},models['net'],rec['prior']['net'])
            network=neural(first,latest,models['net'],rec['full']['net'])
            predictions=mixture(first,latest,ids)
            labels=sorted(set(first))
            candidates=[(labels[p.index(max(p))],max(p)) for p in predictions]
            paired=[]
            for i in ids:
                contacts=[y for j,y in latest.items() if first[i]==first[j]]
                if key.split('/')[1].split('-')[1]=='50' and len(contacts)==2 and len(set(contacts))==1 and first[i] not in contacts:
                    paired.append(int(flags[i]))
                else:
                    paired.append(-1)
            for m,results in [('net',[network[i] for i in ids]),('mix',candidates)]:
                cfg=fit['frozen'][seed][m]
                for suffix,thresholds in [('',cfg['two']),('1',cfg['one']),('95',[9500000]*2)]:
                    methods[m+suffix]=[y if score>=thresholds[int(y!=first[i])] else -1
                                       for i,(y,score) in zip(ids,results)]
            target=[gold[i] for i in ids]
            assert rows[seed+'/'+key]==dict(gold=target,methods=methods,paired=paired,mixture=predictions)
            moved={j for j,v in enumerate(target) if methods['copy'][j]!=v}
            group=groups.setdefault(seed+'/'+key.rsplit('/',1)[0],{})
            for name,ans in methods.items():
                ok={j for j,y in enumerate(target) if ans[j]==y}
                miss={j for j,v in enumerate(ans) if v==-1}
                all_ids=set(range(len(ids)))
                bad=all_ids-ok-miss
                for tag in set(paired)-{-1}:
                    subset={j for j,v in enumerate(paired) if v==tag}
                    code=seed+'/'+key.split('/')[0]+'/'+str(tag)
                    item=pairs.setdefault(code,{}).setdefault(name,[0,0,0])
                    for j,value in enumerate((len(subset),len(subset&ok),len(subset&bad))):
                        item[j]+=value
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
                z=g['net']
                checks[k+'/error']=z['wrong']/z['n']<=.05
                if k==prefix+'0-0':
                    checks[k+'/retain']=z['correct']/z['n']>=.5
                if k==prefix+'100-100':
                    checks[k+'/fix']=z['fix']/z['n']>=.5
            right=sum(g['net']['correct'] for k,g in relevant)
            checks[prefix+'coverage']=right/(64*width*15)>=.2
            checks[prefix+'gain']=right>sum(g['net1']['correct'] for k,g in relevant)
            checks[prefix+'fixed']=(max(g['net95']['wrong']/g['net95']['n'] for k,g in relevant)>.05 or
                                    right>=sum(g['net95']['correct'] for k,g in relevant))
    assert read(root/'score.json')==dict(groups=groups,pairs=pairs,checks=checks,keep=all(checks.values()))
    print('Recreated per-group predictions and both decisions on each independent stream.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
