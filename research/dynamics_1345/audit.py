"""Independent training covariance, scalar filtering and paired decisions."""
from pathlib import Path
import sys
import math
import numpy as np
from train import ROOT,read,fingerprint


def scalar(bits,t):
    high,low,rate=t
    a=b=.5
    for ok in bits:
        a*=high if ok else 1-high
        b*=low if ok else 1-low
        a,b=(1-rate)*a+rate*b,rate*a+(1-rate)*b
    return (high*a+low*b)/(a+b)


def generate(seed,k,theta):
    rng=np.random.default_rng(seed)
    n=8192
    state=rng.integers(2,size=(n,3))
    history=[]
    for _ in range(12):
        history.append(rng.random((n,3))<np.where(state,.9,.2))
        state=(state+(rng.random((n,3))<.04))%2
    y=rng.integers(k,size=n).tolist()
    correct=rng.random((n,3))<np.where(state,.9,.2)
    shifts=rng.integers(1,k,size=(n,3))
    echo=rng.random(n)<.5
    p=[[scalar([v[i,j] for v in history],theta) for j in range(3)] for i in range(n)]
    reports=[[z if correct[i,j] else (z+int(shifts[i,j]))%k for j in range(3)] for i,z in enumerate(y)]
    return p,y,reports,echo



def learn_rate(seed,mu):
    rng=np.random.default_rng(seed+1500000)
    states=[rng.integers(2,size=8192).astype(bool)]
    for t in range(23):
        states.append(states[-1]^(rng.random(8192)<.04))
    yes=rng.random((24,8192))<.55
    independent=rng.random((24,8192))<np.where(yes,.55,.09)
    match=independent|(rng.random((24,8192))<np.where(states,.9,.02))
    q=np.where(yes,mu,(1-mu)/5)
    z=np.where(match,1.,-q/(1-q))
    x=z-z.mean()
    def lag(d):
        return math.fsum(float(a@b) for a,b in zip(x,x[d:]))/((24-d)*8192)
    return max(0,min(.5,(1-lag(2)/lag(1))/2))


def paired(u,k):
    rng=np.random.default_rng(u+100000)
    high=rng.integers(2,size=8192).astype(bool)
    rates=np.where(high,.9,.02)
    copy=rng.random(8192)<rates
    yes=rng.random((24,8192))<.55
    independent=rng.random((24,8192))<np.where(yes,.55,.45/(k-1))
    gate=rng.random((24,8192))
    branches={}
    for name,flips in [('steady',[]),('once',[12]),('repeat',[6,12,18])]:
        match=independent.copy()
        for t in range(24):
            state=~high if sum(t<f for f in flips)%2 else high
            match[t]|=gate[t]<np.where(state,.90,.02)
        branches[name]=match
    return yes,branches,rates,copy


def posterior(z,k,hist,rate):
    a,b=1-z['frac'],z['frac']
    for correct,same in hist:
        q=z['mu'] if correct else (1-z['mu'])/(k-1)
        a*=z['l']+(1-z['l'])*q if same else (1-z['l'])*(1-q)
        b*=z['h']+(1-z['h'])*q if same else (1-z['h'])*(1-q)
        a,b=(1-rate)*a+rate*b,rate*a+(1-rate)*b
    return (z['l']*a+z['h']*b)/(a+b),b/(a+b)


def decision(v,p,k,r):
    def likely(j,y):
        return p[j] if v[j]==y else (1-p[j])/(k-1)
    weights=[likely(0,y)*likely(1,y)*((1-r)*likely(2,y)+r*int(v[2]==v[1])) for y in range(k)]
    top=max(weights)
    prob=top/sum(weights)
    return weights.index(top) if round(prob*1e7)>=7500000 else -1,prob


def audit(root):
    assert read(root/'fit.json')==dict(seeds=[2761453,2761454],widths=[6,8],count=8192)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==4
    checks={}
    groups={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        policy=read(ROOT.parent/'recheck_1343'/'results'/(seed+'.json.gz'))['model']
        assert policy==raw['policy']
        model=raw['model']
        archive=read(ROOT.parent/'dependence_1344'/'results'/(seed+'.json.gz'))
        assert model==archive['model'] and policy==archive['policy']
        hazard=learn_rate(int(seed),model['mu'])
        assert abs(hazard-raw['learning']['hazard'])<1e-12
        for k,u in ((6,2761453),(8,2761454)):
            key=seed+'/'+str(k)
            rec=rows[key]
            p,y,obs,_=generate(u,k,policy['theta'])
            yes,branches,rates,copy=paired(u,k)
            assert abs(rec['hazard']-hazard)<1e-12
            checks[key+'/rate']=abs(hazard-.04)<=.01
            order=[]
            errors=0
            for i,(a,b,c) in enumerate(p):
                if round(a*1e7)<7500000:
                    continue
                errors+=int(y[i]!=obs[i][0])
                x,l,h=1-a,min(b,c),max(b,c)
                f=[1,x,l,h,l*h,x*l,x*h,x*l*h,l*l,h*h,x*x]
                score=math.fsum(q*w for q,w in zip(f,policy['coef']))
                order.append((-round(score*1e7),i))
            idx=[i for _,i in sorted(order)[:len(order)//4]]
            saved=raw['records'][str(k)]
            assert fingerprint(saved['body'])==saved['checksum'] and saved['body']['idx']==idx
            g=groups[key]=dict(n=len(order),asked=len(idx),prior=errors,found=0,copied=0,tests={})
            assert rec['n']==g['n'] and rec['prior']==errors and len(rec['y'])==len(idx)
            tests=g['tests']
            for j,i in enumerate(idx):
                flag=bool(copy[i])
                v=obs[i].copy()
                if flag:
                    v[2]=v[1]
                assert rec['y'][j]==y[i] and rec['flag'][j]==int(flag) and rec['obs'][j]==v
                g['copied']+=int(flag)
                bad=v[0]!=y[i]
                g['found']+=int(bad)
                for case,match in branches.items():
                    hist=list(zip(yes[:,i],match[:,i]))
                    prior=saved['body']['prefix'][case][j]
                    assert abs(sum(prior)-1)<1e-12
                    assert abs(posterior(model,k,hist[:12],hazard)[1]-prior[1])<1e-11
                    methods=tests.setdefault(case,{})
                    prob=dict(rate=rates[i],flag=float(flag),naive=0.)
                    for name,n,d in [('dynamic',24,hazard),('fixed',24,0.),('four',4,0.),('eight',8,0.),('known',24,.04)]:
                        prob[name]=posterior(model,k,hist[-n:],d)[0]
                    for name,rate in prob.items():
                        data=rec['methods'][case][name]
                        act,pr=decision(v,p[i],k,rate)
                        answer,saved_prob=data['results'][j]
                        forecast=data['forecast'][j]
                        assert answer==act and abs(pr-saved_prob/1e7)<5.001e-8 and abs(rate-forecast/1e7)<5.001e-8
                        t=methods.setdefault(name,dict(repair=0,damage=0,net=0,cost=4*errors,lost=0,withdraw=0,squared=0))
                        t['squared']+=(forecast-10000000*int(flag))**2
                        t['cost']+=(1 if act<0 else 4*int(act!=y[i]))-4*int(bad)
                        if act<0:
                            t['withdraw' if bad else 'lost']+=1
                        elif bad and act==y[i]:
                            t['repair']+=1
                            t['net']+=1
                        elif not bad and act!=y[i]:
                            t['damage']+=1
                            t['net']-=1
            for case,methods in tests.items():
                d=methods['dynamic']
                fixed=methods['fixed']
                tag=key+'/'+case
                checks[tag+'/net']=d['repair']>d['damage']
                checks[tag+'/harm']=d['damage']<=d['repair']/4
                checks[tag+'/cost']=d['cost']<errors*4
                if case=='steady':
                    checks[tag+'/retain']=d['net']>=.8*fixed['net']
                    checks[tag+'/fee']=d['cost']/fixed['cost']<=1.05
                else:
                    checks[tag+'/repair']=d['net']>fixed['net']
                    checks[tag+'/damage']=d['damage']<fixed['damage']
                    checks[tag+'/mse']=d['squared']<fixed['squared']
            def total(name):
                return sum(r[name]['cost'] for r in tests.values())
            checks[key+'/window']=all(total('dynamic')/total(m)<=1.03 for m in ('four','eight'))
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified training moments, posterior trajectories, actions and costs.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
