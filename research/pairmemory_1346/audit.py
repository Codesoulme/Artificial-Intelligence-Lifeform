"""Independent likelihood, transfer, scalar replay and error checks."""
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
    n=16384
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



GRID=[0.,.08,.16,.24]


def stream(seed,n,k):
    rng=np.random.default_rng(seed)
    rate=rng.integers(2,size=n)*.16
    state=rng.integers(2,size=n).astype(bool)
    states=[]
    events=[]
    for _ in range(32):
        states.append(state)
        switch=rng.random(n)<rate
        events.append(switch)
        state=state^switch
    right=rng.random((32,n))<.55
    same=rng.random((32,n))<np.where(right,.55,.45/(k-1))
    same|=rng.random((32,n))<np.where(states,.90,.02)
    return right,same,rate,np.array(events),rng.random(n)<np.where(state,.9,.02)


def verify_fit(seed,model):
    z=model['z']
    a,b,*_=stream(seed+1700000,8192,6)
    cols=[]
    for r in GRID:
        lo=np.full(8192,1-z['frac'])
        hi=np.full(8192,z['frac'])
        for correct,same in zip(a,b):
            mismatch=np.where(correct,1-z['mu'],1-(1-z['mu'])/5)
            x=mismatch*(1-z['l'])
            y=mismatch*(1-z['h'])
            lo*=np.where(same,1-x,x)
            hi*=np.where(same,1-y,y)
            lo,hi=(1-r)*lo+r*hi,(1-r)*hi+r*lo
        cols.append(lo+hi)
    w=np.full(4,.25)
    for i in range(33):
        terms=w[:,None]*cols
        denom=terms.sum(0)
        assert abs(np.log(denom).sum()-model['trace'][i])<1e-7
        if i<32:
            w=(terms/denom).mean(1)
    assert np.max(abs(w-model['weights']))<1e-10


def bank(z,k,hist,weights,state=None):
    raw=[]
    for j,r in enumerate(GRID):
        a,b=(weights[j]*(1-z['frac']),weights[j]*z['frac']) if state is None else state[j]
        for correct,same in hist:
            q=z['mu'] if correct else (1-z['mu'])/(k-1)
            a*=z['l']+(1-z['l'])*q if same else (1-z['l'])*(1-q)
            b*=z['h']+(1-z['h'])*q if same else (1-z['h'])*(1-q)
            a,b=(1-r)*a+r*b,r*a+(1-r)*b
        raw.append([a,b])
    norm=sum(x+y for x,y in raw)
    return [[x/norm,y/norm] for x,y in raw]


def extract(z,state):
    return (sum(x*z['l']+y*z['h'] for x,y in state),
            sum((x+y)*r for (x,y),r in zip(state,GRID)))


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
    assert read(root/'fit.json')==dict(seeds=[2761463,2761464],widths=[6,8],count=16384)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==4
    checks={}
    groups={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        params=raw['model']
        policy=params['policy']
        model=params['z']
        archive=read(ROOT.parent/'dynamics_1345'/'results'/(seed+'.json.gz'))
        assert model==archive['model'] and policy==archive['policy']
        assert params['uniform']==archive['learning']['hazard']
        verify_fit(int(seed),params)
        weights=params['weights']
        mean=sum(a*b for a,b in zip(weights,GRID))
        for k,u in ((6,2761463),(8,2761464)):
            key=seed+'/'+str(k)
            rec=rows[key]
            p,y,obs,_=generate(u,k,policy['theta'])
            yes,match,rates,events,copy=stream(u+100000,16384,k)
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
            tests={}
            assert rec['n']==len(order) and rec['prior']==errors
            prefixes=saved['body']['prefix']
            for j,i in enumerate(idx):
                hist=list(zip(yes[:,i],match[:,i]))
                flag=bool(copy[i])
                v=obs[i].copy()
                if flag:
                    v[2]=v[1]
                assert rec['y'][j]==y[i] and rec['flag'][j]==int(flag) and rec['obs'][j]==v
                assert rec['speed'][j]==round(rates[i]*1e7)
                assert rec['changes'][j]==events[:,i].sum() and rec['last'][j]==events[-1,i]
                assert rec['recent'][j]==any(events[-3:,i])
                initial=bank(model,k,hist[:24],weights)
                assert np.max(abs(np.array(initial)-prefixes[j]))<1e-11
                pred=dict(personal=extract(model,bank(model,k,hist,weights)),
                          shift=extract(model,bank(model,k,hist[24:],weights,prefixes[j-1])),
                          flag=(float(flag),rates[i]))
                for name,n,r in [('fixed',32,0.),('four',4,0.),('eight',8,0.),('oracle',32,rates[i]),
                                 ('uniform',32,params['uniform']),('average',32,mean)]:
                    pred[name]=(posterior(model,k,hist[-n:],r)[0],r)
                tags=['all','volatile' if rates[i] else 'steady']
                if any(events[-3:,i]):
                    tags.append('recent')
                if sum(events[:,i])>=2:
                    tags.append('repeat')
                if events[-1,i]:
                    tags.append('last')
                bad=v[0]!=y[i]
                for tag in tags:
                    z=tests.setdefault(tag,dict(n=0,wrong=0,methods={}))
                    z['n']+=1
                    z['wrong']+=int(bad)
                for name,(r,hazard) in pred.items():
                    data=rec['methods'][name]
                    act,pr=decision(v,p[i],k,r)
                    ans,top=data['results'][j]
                    forecast=data['forecast'][j]
                    speed=data['speed'][j]
                    assert ans==act and abs(pr-top/1e7)<5.001e-8
                    assert abs(r-forecast/1e7)<5.001e-8 and abs(hazard-speed/1e7)<5.001e-8
                    for tag in tags:
                        t=tests[tag]['methods'].setdefault(name,dict(repair=0,damage=0,net=0,cost=0,
                                              lost=0,withdraw=0,squared=0,speed=0))
                        t['squared']+=(forecast-10000000*int(flag))**2
                        t['speed']+=(speed-round(rates[i]*1e7))**2
                        t['cost']+=1 if act<0 else 4*int(act!=y[i])
                        if act<0:
                            t['withdraw' if bad else 'lost']+=1
                        elif bad and act==y[i]:
                            t['repair']+=1
                            t['net']+=1
                        elif not bad and act!=y[i]:
                            t['damage']+=1
                            t['net']-=1
            groups[key]=dict(n=len(order),prior=errors,outside=4*(errors-tests['all']['wrong']),tests=tests)
            all_methods=tests['all']['methods']
            z=all_methods['personal']
            for name in ('uniform','average','shift'):
                checks[key+'/'+name]=z['squared']<all_methods[name]['squared']
            checks[key+'/speed']=z['speed']<all_methods['average']['speed']
            checks[key+'/net']=z['repair']>z['damage']
            checks[key+'/benefit']=z['cost']<tests['all']['wrong']*4
            checks[key+'/cost']=all(z['cost']/all_methods[m]['cost']<=1.03 for m in ('uniform','four','eight'))
            stable,fast=[tests[c]['methods'] for c in ('steady','volatile')]
            checks[key+'/stable']=stable['personal']['net']>=.8*stable['fixed']['net']
            checks[key+'/volatile']=fast['personal']['cost']<fast['fixed']['cost']
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified population fit, memory transfer, hazard estimates, reports and losses.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
