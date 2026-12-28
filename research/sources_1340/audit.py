"""Scalar source-by-source replay, including an independent moment calculation."""
from pathlib import Path
import sys
import math
import numpy as np
from train import ROOT,read,fingerprint


def moments(seed):
    r=np.random.default_rng(seed)
    state=r.integers(2,size=4096).astype(bool)
    states=[state]
    for _ in range(23):
        states.append(states[-1]^(r.random(4096)<.04))
    table=[(r.random(4096)<np.where(v,.9,.2)).astype(int) for v in states]
    mu=sum(int(a.sum()) for a in table)/(24*4096)
    def lag(k):
        return math.fsum(float((a-mu)@(b-mu)) for a,b in zip(table,table[k:]))/((24-k)*4096)
    c=lag(1)
    rho=lag(2)/c
    radius=math.sqrt(c/rho)
    return mu+radius,mu-radius,(1-rho)/2


def revise(p,params,ok):
    hi,lo,r=params
    w=p*(hi if ok else 1-hi)
    v=(1-p)*(lo if ok else 1-lo)
    return ((1-r)*w+r*v)/(w+v)


def decide(reports,probs,single):
    if single:
        i=probs.index(max(probs))
        reports,probs=[reports[i]],[probs[i]]
    likelihood=[math.prod(p if v==c else (1-p)/5 for v,p in zip(reports,probs)) for c in range(6)]
    best=max(likelihood)
    prob=best/sum(likelihood)
    return likelihood.index(best) if round(prob*1e7)>=7500000 else -1,prob


def audit(root):
    assert read(root/'fit.json')==dict(seed=761340,count=96)
    rows=read(root/'decisions.json.gz')
    rng=np.random.default_rng(761340)
    ranks=[rng.permutation(12).tolist() for _ in range(96)]
    removed=rng.integers(12,size=96).tolist()
    order=[[rng.permutation(12).tolist() for w in range(96)] for t in range(24)]
    truth=rng.integers(6,size=24*96*4).reshape(24,96,4).tolist()
    coin=rng.random(24*96*12).reshape(24,96,12).tolist()
    offset=rng.integers(1,6,size=24*96*12).reshape(24,96,12).tolist()
    groups={}
    effects={}
    checks={}
    for seed in ('282000','283000'):
        archive=read(root/(seed+'.json.gz'))
        theta=rows[seed]['theta']
        assert max(abs(a-b) for a,b in zip(theta,moments(int(seed))))<1e-12
        assert theta==archive['theta'] and fingerprint(archive['state'])==archive['checksum']
        checks[seed+'/fit']=all(abs(u-v)<=e for u,v,e in zip(theta,[.9,.2,.04],[.04,.04,.015]))
        for case in ('steady','change','remove'):
            key=seed+'/'+case
            data=rows[seed]['records'][case]
            assert archive['records'][case]['actions']==data['local']
            if case!='steady':
                eff=effects[key]=dict(n=0,outside=0,changed=0,repaired=0,damaged=0,new_wrong=0)
                prev=rows[seed]['records']['steady' if case=='change' else 'change']['local']
            for w,ranks_w in enumerate(ranks):
                a=[.5]*12
                b=[.5]*12
                wins=[0]*12
                count=[0]*12
                for t in range(24):
                    if t==12:
                        for name,arr in zip(('local','known','wins','total'),(a,b,wins,count)):
                            assert max(abs(v-u) for v,u in zip(archive['state'][name][w],arr))<1e-11
                    pooled=(1+sum(wins))/(2+sum(count))
                    for j,y in enumerate(truth[t][w]):
                        sources=order[t][w][3*j:3*j+3]
                        affected=any(ranks_w[s] in (0,1,6,7) for s in sources)
                        dropped=removed[w] in sources
                        values=[]
                        rates=[]
                        ids=[]
                        for i,s in enumerate(sources,3*j):
                            if case=='remove' and t>=12 and s==removed[w]:
                                continue
                            high=ranks_w[s]<6
                            if case!='steady' and t>=12 and ranks_w[s] in (0,1,6,7):
                                high=not high
                            prob=.9 if high else .2
                            values.append(y if coin[t][w][i]<prob else (y+offset[t][w][i])%6)
                            ids.append(s)
                            rates.append(prob)
                        local=[a[s]*theta[0]+(1-a[s])*theta[1] for s in ids]
                        methods=dict(local=local,one=local,known=[.9*b[s]+.2*(1-b[s]) for s in ids],
                          privileged=rates,separate=[(wins[s]+1)/(count[s]+2) for s in ids],pooled=[pooled]*len(ids))
                        tags=[str(t+1)]
                        if t>=12:
                            tags.append('late')
                        if affected:
                            tags.append('early' if t<12 else 'onset' if t<16 else 'end')
                        for m,probs in methods.items():
                            act,conf=decide(values,probs,m=='one')
                            u,v=data[m][t][w][j]
                            assert u==act and abs(conf-v/1e7)<5.001e-8
                            for tag in tags:
                                z=groups.setdefault(key+'/'+tag,{}).setdefault(m,
                                     dict(n=0,right=0,wrong=0,skip=0,cost=0))
                                z['n']+=1
                                z['right' if act==y else 'skip' if act<0 else 'wrong']+=1
                                z['cost']+=0 if act==y else 1 if act<0 else 4
                        if case!='steady':
                            old=prev[t][w][j]
                            new=data['local'][t][w][j]
                            if t>=12 and (affected if case=='change' else dropped):
                                eff['n']+=1
                                x,z=old[0],new[0]
                                eff['changed']+=int(x!=z)
                                eff['repaired']+=int(x not in (y,-1) and z==y)
                                eff['damaged']+=int(x==y and z not in (y,-1))
                                eff['new_wrong']+=int(x in (y,-1) and z not in (y,-1))
                            else:
                                eff['outside']+=int(old!=new)
                        for s,x in zip(ids,values):
                            ok=x==y
                            a[s]=revise(a[s],theta,ok)
                            b[s]=revise(b[s],(.9,.2,.04),ok)
                            count[s]+=1
                            wins[s]+=ok
            g=groups[key+'/late']
            z=g['local']
            assert z['n']==4608
            checks[key+'/cost']=all(z['cost']<n for n in (4608,g['pooled']['cost'],g['one']['cost']))
            checks[key+'/known']=z['cost']/g['known']['cost']<=1.05
            checks[key+'/risk']=z['wrong']/4608<=.1 and z['right']+z['wrong']>=2304
            if case=='change':
                g=groups[key+'/end']
                checks[key+'/end']=g['local']['cost']<g['separate']['cost']
            if case!='steady':
                checks[key+'/local']=eff['outside']==0
    assert read(root/'score.json')==dict(groups=groups,effects=effects,checks=checks,keep=all(checks.values()))
    print('Scalar source assignment, fusion, withdrawal and local decisions checked.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
