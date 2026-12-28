"""Enumerate all old/new choices and compare them to graph decisions."""
from pathlib import Path
from collections import Counter
from itertools import product
import sys
import math
import numpy as np
from train import ROOT,read
from pairloc_1367.audit import decode


def scenes(u,n,k,count,double=False):
    rnd=np.random.default_rng(u)
    menu=[(a,b) for a in range(n) for b in range(a+1,n)]
    for i in range(count):
        old=rnd.integers(0,4,n).tolist()
        now=[(a+b)%4 for a,b in zip(old,rnd.integers(1,4,n).tolist())]
        m=2 if double else (int(rnd.integers(3,n+1)) if i%4==3 else i%4)
        bad=rnd.choice(n,size=m,replace=False).tolist()
        truth=[a if j in bad else now[j] for j,a in enumerate(old)]
        obs=[]
        for t in rnd.choice(len(menu),size=k,replace=False):
            a,b=menu[t]
            obs.append((a,b,int(truth[a]==truth[b])))
        yield old,now,bad,obs


def readout(step,j):
    return [max(range(4),key=lambda k:a[k]+b[k]) for a,b in step['reads'][j]['score'][:6]]


def inspect(data,j,old,now,k):
    wanted=[]
    prev=None
    faults=0
    count=0
    for name in ['first','edits','again']:
        if name=='again':
            assert data['restored'][j]==data['before' if k else 'current'][j]
            if not k:
                assert prev==data['begin'][j]
            else:
                wanted=old[:]
            prev=data['begin'][j]
        assert len(data[name])==6
        for i,step in enumerate(data[name]):
            if prev is not None:
                assert step['before'][j]==prev
            prev=step['after'][j]
            active=name!='again' or (bool(k) and i not in k)
            assert step['destinations'][j]==(i if active else None)
            val=(old if name=='first' else now)[i]
            assert step['values'][j]==val
            if not active:
                assert step['before'][j]==prev and step['stats'][j] is None
            else:
                if name=='first':
                    wanted.append(val)
                else:
                    wanted[i]=val
                assert set(step['stats'][j])=={'m2.','m4.'}
            n=len(wanted)
            r=step['reads'][j]
            pred=readout(step,j)[:n]
            count+=n
            faults+=sum(x!=y for x,y in zip(pred,wanted,strict=True))
            faults+=int(pred!=r['reverse'][:n] or r['scoreGap']>1e-6 or r['coverGap']>1e-6)
            faults+=sum(sum(x)<=.99*len(x) for x in r['coverage'][:n])
            for a in (step['stats'][j] or {}).values():
                faults+=int(a['rank']!=n or a['current']>1e-6 or a['spill']>1e-6)
    return count,faults,pred


def training(data,u):
    counts=np.zeros((16,2),dtype=int)
    for old,now,bad,obs in scenes(u,4,5,512):
        for a,b,y in obs:
            x=old[a] if a in bad else now[a]
            z=old[b] if b in bad else now[b]
            counts[4*x+z,y]+=1
    assert data['counts']==counts.tolist()
    w,b,v,d=map(np.asarray,data['weights'])
    p=[1/(1+math.exp(-float(np.tanh(w[i]+w[j+4]+b)@v+d[0]))) for i,j in product(range(4),repeat=2)]
    assert np.max(abs(np.array(p)-data['prob']))<1e-12
    loss=-sum(c[0]*math.log(1-x)+c[1]*math.log(x) for c,x in zip(counts,p))/2560
    assert abs(loss-data['final'])<1e-10
    return [int(x>=.5) for x in p]


def evaluate_masks(old,now,obs,table,masks,full):
    values=list(zip(now,old))
    edges=[]
    feasible=full
    for a,b,y in obs:
        edge=0
        for x,z in product(range(2),repeat=2):
            if table[4*values[a][x]+values[b][z]]==y:
                edge|=masks[a][x]&masks[b][z]
        feasible&=edge
        edges.append(edge)
    def forced(mask):
        return [j for j,(zero,_) in enumerate(masks) if mask and not zero&mask]
    domain=full
    one=None
    while True:
        nxt=domain
        for edge in edges:
            active=domain&edge
            for zero,both in masks:
                if not active&zero:
                    nxt&=both
                if not active&both:
                    nxt&=zero
        if one is None:
            one=forced(nxt)
        if domain==nxt:
            break
        domain=nxt
    return feasible.bit_count(),forced(feasible),one,forced(domain)


def audit(root):
    panels={'six':[5761686,6,9,256],'eight':[5761688,8,12,256],'twelve':[5761692,12,18,256],
            'live':[6761680,6,9,8],'regression':[6761670,6,9,320]}
    assert read(root/'fit.json')==dict(seeds=[3761680,4761680],steps=600,panels=panels)
    rows=read(root/'decisions.json.gz')
    equality=[int(a==b) for a,b in product(range(4),repeat=2)]
    slots=[[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35]],
           [[19,24,34],[19,24,35],[16,24,34],[18,24,34],[17,24,34],[19,26,35],[19,25,35],[19,27,35]]]
    groups={}
    checks={}
    for turn,key in enumerate(('282000','283000')):
        data=read(root/(key+'.json.gz'))
        assert data['items']==slots[turn][::1-2*turn] and data['seed']==int(key)
        prior=read(ROOT.parent/'pairloc_1367/results'/(key+'.json.gz'))
        legacy=decode(prior['nets']['relation'],False)
        learned=training(data['nets'],3761680+turn*1000000)
        for name,args in panels.items():
            n=args[1]
            full=(1<<(1<<n))-1
            masks=[]
            for j in range(n):
                bit=sum(1<<z for z in range(1<<n) if z&(1<<j))
                masks.append((full^bit,bit))
            tag=key+'/'+name
            stats={m:Counter() for m in ['legacy','chain','direct','one','local']}
            reads=faults=oldfail=repeat=0
            assert len(rows[tag])==len(data['panels'][name])==args[3]
            for j,(old,now,bad,obs) in enumerate(scenes(*args,double=name=='regression')):
                seen=readout(data['first'][-1],j) if name=='live' else old
                current=readout(data['edits'][-1],j) if name=='live' else now
                possible,required,_,_=evaluate_masks(old,now,obs,equality,masks,full)
                direct=evaluate_masks(seen,current,obs,equality,masks,full)[1]
                _,chain,one,local=evaluate_masks(seen,current,obs,learned,masks,full)
                pred=[i for i,v in enumerate(legacy(seen,current,obs)[:-1]) if v>=.95]
                if name=='regression':
                    saved=prior['panels']['double']['relation'][j]['choice']
                    assert pred==([] if saved is None else [saved])
                choices=dict(chain=chain,one=one,local=local,direct=direct,legacy=pred)
                assert choices==data['panels'][name][j]
                if set(pred)-set(bad):
                    oldfail+=1
                    repeat+=int(bool(set(chain)-set(bad)))
                count,err,end=inspect(data,j,old,now,chain) if name=='live' else (0,0,None)
                reads+=count
                faults+=err
                conflicts={}
                for m,pick in choices.items():
                    v=[x if k in pick else current0 for k,(x,current0) in enumerate(zip(old,now))]
                    conflicts[m]=sum((v[a]==v[b])!=y for a,b,y in obs)
                    c=stats[m]
                    c['needed']+=len(required)
                    c['edits']+=len(pick)
                    c['hit']+=sum(k in pick for k in required)
                    c['wrong']+=sum(k not in bad for k in pick)
                    c['unsupported']+=sum(k not in required for k in pick)
                    c['missing']+=sum(k not in pick for k in bad)
                    c['multi']+=int(len(pick)>=2)
                    c['mismatch']+=int(pick!=required)
                    c['complete']+=int(pick==sorted(bad))
                    c['conflict']+=int(conflicts[m]!=0)
                    c['disagree']+=int(pick!=direct)
                    c['errors']+=len(bad)
                assert rows[tag][j]==dict(choices=choices,required=required,bad=bad,possible=possible,
                                         final=end,checks=count,faults=err,conflicts=conflicts)
            groups[tag]=dict(methods=stats,reads=reads,faults=faults)
            main=stats['chain']
            if name=='live':
                checks[tag]=faults==main['mismatch']==0 and main['multi']>0
            elif name=='regression':
                checks[tag]=oldfail==12 and repeat==0
            else:
                checks[tag]=sum(main[k] for k in ('wrong','unsupported','mismatch','disagree'))==0
    assert set(rows)==set(groups)
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified assignment sets, learned relations and multi-edit replay.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
