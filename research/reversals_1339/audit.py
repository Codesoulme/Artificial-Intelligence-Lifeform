"""Reconstruct every scalar history independently of the batch scoring code."""
from pathlib import Path
import math
import sys
import numpy as np
from train import ROOT,read,fit_model,fingerprint


def data():
    rng=np.random.default_rng(761339)
    for i in range(512):
        start=[1 if k<10 else -1 for k in rng.permutation(12)]
        common=[1 if k<4 else -1 for _ in range(2) for k in rng.permutation(8)]
        obs=rng.random((16,2))
        positive=[1 if a<.8 else -1 for a in obs[:,0]]
        negative=[1 if a<.2 else -1 for a in obs[:,1]]
        yield [start,[-v for v in start]],{'continue':[positive,negative],
                        'reverse':[negative,positive],'neutral':[common,common]}


def step(weights,h,x):
    w,u,b,v,d=weights
    return np.tanh(w.T@h+(u if x==1 else -u)+b)


def check(p,rec,i,col):
    assert abs(p-rec['scores'][i][col]/1e7)<5.001e-8
    act=int(p>=.75)
    assert act==rec['acts'][i][col]
    return act


def verify(prefix,tail,models,states,row,col):
    path=prefix+tail
    branch=.5
    mass=1.
    hist={k:[] for k in row}
    h=states.copy()
    for n,val in enumerate(path,1):
        a=.8 if val>0 else .2
        norm=a*branch+(1-a)*(1-branch)
        branch=.02+.96*a*branch/norm
        mass*=norm
        if n<12:
            continue
        values={}
        for m,params in models.items():
            if n>12:
                h[m]=step(params,h[m],val)
            values[m]=1/(1+math.exp(-float(params[3]@h[m]+params[4][0])))
        pos=path[:n].count(1)
        hi=.5*.8**pos*.2**(n-pos)
        lo=.5*.2**pos*.8**(n-pos)
        values['filter']=.95*branch+.20*(1-branch)
        values['mixture']=(.95*hi+.2*lo+values['filter']*mass)/(hi+lo+mass)
        values['counts']=(.95*hi+.2*lo)/(hi+lo)
        values['four']=.2+.75/(1+4.**(-sum(path[n-4:n])))
        assert values.keys()==row.keys()
        for m,p in values.items():
            hist[m].append(check(p,row[m],n-12,col))
    return hist


def wait(correct):
    return next((i for i,ok in enumerate(correct[1:]) if ok),16)


def audit(root):
    assert read(root/'fit.json')==dict(seed=761339,count=512)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==6
    groups={}
    checks={}
    totals={}
    recovery={}
    for seed in ('282000','283000'):
        models,trace=fit_model(int(seed))
        raw=read(root/(seed+'.json.gz'))
        assert trace==raw['trace'] and set(models)==set(raw['records'])=={'steady','switch','mixed'}
        for m,z in raw['records'].items():
            assert z['checksum']==fingerprint(z['state']) and z['state']['length']==12
            for case,rec in z['reads'].items():
                assert rec==rows[seed+'/'+case][m]
        runs=recovery[seed]={}
        costs=totals[seed]={}
        for number,(prefix,tails) in enumerate(data()):
            states=[{},{}]
            for side in range(2):
                for m,params in models.items():
                    state=np.zeros(8)
                    for obs in prefix[side]:
                        state=step(params,state,obs)
                    states[side][m]=state
                    saved=raw['records'][m]['state']['h'][2*number+side]
                    assert max(abs(state-saved))<1e-11
            for case,pair in tails.items():
                key=seed+'/'+case
                histories=[verify(prefix[s],pair[s],models,states[s],rows[key],2*number+s) for s in range(2)]
                if case=='reverse':
                    histories.reverse()
                delays={}
                for m,hi in histories[0].items():
                    lo=histories[1][m]
                    correct=[]
                    for i,(a,b) in enumerate(zip(hi,lo)):
                        z=groups.setdefault(key+'/'+str(i),{}).setdefault(m,
                            dict(high=0,low=0,right=0,reverse=0,cost10=0))
                        z['high']+=a
                        z['low']+=b
                        correct.append(a>b)
                        z['right']+=int(a>b)
                        z['reverse']+=int(a<b)
                        fee=(2 if a else 10)+(32 if b else 10)
                        z['cost10']+=fee
                        if i in (8,16):
                            costs[m]=costs.get(m,0)+fee
                    if case=='reverse':
                        z=runs.setdefault(m,dict(hist=[0]*15,by8=0,wrong=0,
                                              high_wrong=0,low_wrong=0,paired=[0,0,0]))
                        first=next((i for i in range(1,15) if all(correct[i:i+3])),0)
                        z['hist'][first]+=1
                        z['by8']+=int(1<=first<=8)
                        delays[m]=wait(correct)
                        z['wrong']+=delays[m]
                        z['high_wrong']+=wait(hi)
                        z['low_wrong']+=wait([not a for a in lo])
                for m,v in delays.items():
                    d=delays['mixed']-v
                    runs[m]['paired'][0 if d<0 else 2 if d>0 else 1]+=1
        for k,min_rate in [('neutral/8',.7),('continue/16',.85),('reverse/8',.7),('reverse/16',.85)]:
            key=seed+'/'+k
            checks[key]=groups[key]['mixed']['right']/512>=min_rate
        checks[seed+'/by8']=sum(runs['mixed']['hist'][1:9])/512>=.7
        checks[seed+'/cost']=all(costs['mixed']<x for x in (costs['steady'],costs['switch'],61440))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,totals=totals,
                            recovery=recovery,keep=not any(not v for v in checks.values()))
    print('Checked scalar histories, paired delays, costs and gates.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
