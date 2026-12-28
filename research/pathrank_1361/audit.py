"""Reconstruct the bounded search as intersections of complete trace sets."""
from collections import Counter
from pathlib import Path
import math
import sys
import numpy as np
from train import ROOT,read
from clamped_1360.audit import locked_edges,FIXED,allowed,world,design
from pathjoins_1355.audit import prune,combine
NAMES=['learned','fixed','uniform','lex','random']


def panels(size,bank):
    rng=np.random.default_rng(8761610+size)
    people=list(range(4**size))
    def draw(r):
        return [(int(r.integers(2)),r.integers(size,size=n).tolist()) for n in range(12,28)]
    if size==5:
        first=[p for p,_,_,_ in design(5761580,False,5,[])]
        people=sorted(set(people)-set(first))
        second_rng=np.random.default_rng(7761605)
        second=second_rng.choice(people,96,replace=False).tolist()
        people=sorted(set(people)-set(second))
        assert len(people)==832
    for i,p in enumerate(rng.choice(people,96,replace=False).tolist()):
        yield i,p,rng.choice(len(bank),7 if size==5 else 9,replace=False).tolist(),draw(rng)
    if size==5:
        first_rng=np.random.default_rng(6761595)
        for _ in range(80):
            seq=draw(first_rng)
        yield 96,first[79],[291,80,105,215,268,126,110],[seq[j] for j in (0,1,9,11)]
        for _ in range(76):
            idx=second_rng.choice(len(bank),49,replace=False).tolist()
            seq=draw(second_rng)
        assert idx[:1]+idx[1::8]==[28,215,97,138,3,264,95]
        yield 97,second[75],idx[:1]+idx[1::8],[seq[5]]


def verify_steps(rows,masks,values,seed,mode,steps,full):
    rng=np.random.default_rng(seed)
    active=[full]
    def vector(mask):
        return tuple(-1 if mask&a and mask&b else int(bool(mask&b)) for a,b in masks)
    def priority(mask):
        v=vector(mask)
        weight=math.prod((values[j] if x==1 else 1-values[j]) for j,x in enumerate(v) if x!=-1)
        return (-round(weight*10**12),v)
    for row,step in zip(sorted(rows,key=len),steps,strict=True):
        assert len(active)*len(row)==step['checks']<=12
        candidates={a&b for a in active for b in row if a&b}
        ordered=sorted(candidates,key=vector)
        if mode=='random':
            ordered=[ordered[j] for j in rng.permutation(len(ordered)).tolist()]
        elif mode!='lex':
            ordered=sorted(candidates,key=priority)
        active=ordered[:3]
        assert step['remaining']==[list(vector(a)) for a in active]
    kept=combine(active)
    assert kept.bit_count()==sum(a.bit_count() for a in active)
    return kept


def check_stats(doc,v,truth,joint,mask,allmask,p,n):
    stats=Counter(found=int(bool(mask)),retained=(mask>>p)&1,full=int(mask==allmask),checks=n,
                  coverage=round(mask.bit_count()*1000000/allmask.bit_count()))
    for x,y,z,a in zip(v,truth,joint,doc['actions'],strict=True):
        assert a==(-1 if abs(x-500000)<250000 else int(x>500000))
        resolved=z in [0,1000000]
        stats['known']+=int(resolved)
        stats['knownError']+=int(resolved and a==1-y)
        stats['missed']+=int(resolved and a<0)
        stats['collapsed']+=int(not resolved and x in [0,1000000])
        stats['actual']+=(1000000*y-x)**2
        stats['deviation']+=(z-x)**2
        stats['skip']+=int(a<0)
        stats['correct']+=int(a==y)
        stats['wrong']+=int(a==1-y)
        stats['cost']+=1 if a<0 else 4*int(a!=y)
    assert doc['stats']==dict(stats)
    return stats


def audit(root):
    assert read(root/'fit.json')==dict(test=8761610,order=9761610,sizes=[5,6],width=3,lengths=list(range(12,28)))
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    seeds=['282000','283000']
    raw={s:read(root/(s+'.json.gz')) for s in seeds}
    params={s:read(ROOT.parent/'factorlearn_1358/results'/(s+'.json.gz'))['learned']['params'] for s in seeds}
    checks={}
    groups={}
    regression=Counter()
    assert len(rows)==388 and all(len(r)==194 for r in raw.values())
    for size in (5,6):
        rules,bank,paths,masks,trace=world(size)
        factors={}
        for key,clusters in paths.items():
            q=bank[key[0]]
            factors[key]=[]
            for mask in clusters:
                states=(q[0],)+trace(rules[mask.bit_length()-1],q)
                factors[key].append({2*j+x:y for j,x,y in zip(q[1],states[:-1],states[1:],strict=True)})
        full=(1<<len(rules))-1
        for i,p,ids,seq in panels(size,bank):
            hist=[(j,trace(rules[p],bank[j])[-1]) for j in ids]
            clauses=prune([paths[label] for label in hist])
            local=[sum(v)/len(v) for v in allowed(hist,bank,paths,masks)]
            truth=[trace(rules[p],q)[-1] for q in seq]
            if i>=96:
                assert truth==([1,0,0,1] if i==96 else [0])
            keep=full
            for label in hist:
                keep&=combine(paths[label])
            assert keep&(1<<p)
            possible=[j for j in range(len(rules)) if keep&(1<<j)]
            outcomes={j:[trace(rules[j],q)[-1] for q in seq] for j in possible}
            def mean(mask):
                if not mask:
                    return [500000]*len(seq)
                part=[a for j,a in outcomes.items() if (mask>>j)&1]
                return [round(1000000*sum(c)/len(part)) for c in zip(*part)]
            joint=mean(keep)
            for s in seeds:
                key=f'{s}/{size}'
                case=raw[s][f'{size}/{i}']
                assert case['ids']==ids and case['ys']==[a for _,a in hist] and case['truth']==truth
                assert case['possible']==len(possible) and case['joint']==joint and set(case['results'])==set(NAMES)
                docs=rows[key+'/'+str(i)]
                group=groups.setdefault(key,{m:Counter() for m in NAMES+['joint']})
                for m in NAMES+['joint']:
                    mask=keep
                    count=0
                    if m!='joint':
                        theta={'learned':params[s],'fixed':FIXED}.get(m)
                        prob=locked_edges(factors,size,hist,theta,local) if theta else [.5]*(2*size)
                        result=case['results'][m]
                        steps=result['steps']
                        mask=verify_steps(clauses,masks,prob,9761610+size*1000+i,m,steps,full)
                        assert not mask&~keep and result['count']==mask.bit_count()
                        assert result['values']==mean(mask) and result['retained']==bool(mask&(1<<p))
                        count=sum(step['checks'] for step in steps)
                    stats=check_stats(docs[m],mean(mask),truth,joint,mask,keep,p,count)
                    if i<96:
                        group[m].update(stats)
                    elif m=='learned':
                        regression[s]+=stats['correct']
        for s in seeds:
            key=f'{s}/{size}'
            g=groups[key]
            a=g['learned']
            checks[key+'/found']=a['found']==96
            checks[key+'/known']=a['missed']+a['knownError']==0
            checks[key+'/collapsed']=a['collapsed']*20+a['known']<=1536
            for m in NAMES[1:]:
                checks[key+'/'+m]=a['retained']>=g[m]['retained']
        for m in NAMES[1:]:
            checks[f'{size}/{m}']=sum(groups[f'{s}/{size}'][m]['cost']-groups[f'{s}/{size}']['learned']['cost'] for s in seeds)>0
    for s in seeds:
        checks[s+'/regression']=regression[s]==5
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified each beam by complete trace intersections.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
