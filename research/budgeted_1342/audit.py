"""Enumerate 36 report pairs independently and replay each question budget."""
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read,learn,fingerprint


def replay():
    n=4096
    rng=np.random.default_rng(761342)
    state=rng.integers(2,size=(n,3)).astype(bool)
    states=[state]
    for _ in range(12):
        states.append(states[-1]^(rng.random((n,3))<.04))
    hits=[rng.random((n,3))<np.where(u,.90,.20) for u in states]
    y=rng.integers(6,size=n).tolist()
    d=rng.integers(1,6,size=(n,3)).tolist()
    x=[[v if hits[-1][i,j] else (v+d[i][j])%6 for j in range(3)] for i,v in enumerate(y)]
    gate=rng.random(n)
    rng=np.random.default_rng(761343)
    truth=rng.integers(6,size=n).tolist()
    delta=rng.integers(1,6,size=(n,2)).tolist()
    ok=rng.random((n,2))<.55
    pair=[[v if ok[i,j] else (v+delta[i][j])%6 for j in range(2)] for i,v in enumerate(truth)]
    toss=rng.random(n)
    return hits[:-1],x,y,gate,pair,toss


def scalar(bits,t):
    high,low,rate=t
    a=b=.5
    for ok in bits:
        a*=high if ok else 1-high
        b*=low if ok else 1-low
        a,b=(1-rate)*a+rate*b,rate*a+(1-rate)*b
    return (high*a+low*b)/(a+b)


def row(p,report):
    return [p if y==report else (1-p)/5 for y in range(6)]


def answer(mass):
    best=max(mass)
    prob=best/sum(mass)
    return mass.index(best) if round(prob*1e7)>=7500000 else -1,prob


def scheme(p):
    a,b,c=p
    equal=sum(u*v for u,v in zip(row(a,0),row(b,0)))
    cond=a*b/equal
    # Fix the true class to zero by permutation symmetry.
    value=0.
    for v,pv in enumerate(row(cond,0)):
        bvec=row(b,v)
        for w,pw in enumerate(row(c,0)):
            cvec=row(c,w)
            first=answer(cvec)[0]
            second=answer([x*y for x,y in zip(bvec,cvec)])[0]
            def fee(act):
                return 1 if act==-1 else 0 if act==0 else 4
            value+=pv*pw*(fee(first)-fee(second))
    return equal,value


def audit(root):
    assert read(root/'fit.json')==dict(seed=761342,count=4096)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==24
    bits,orig,y,gate,pair,toss=replay()
    groups={}
    checks={}
    for seed in ('282000','283000'):
        theta=learn(int(seed))
        raw=read(root/(seed+'.json.gz'))
        assert theta==raw['theta'] and raw['checksum']==fingerprint(raw['state'])
        probs=[[scalar([u[i,j] for u in bits],theta) for j in range(3)] for i in range(4096)]
        estimates=[scheme(p) for p in probs]
        mu=sum(theta[:2])/2
        chance=mu*mu+5*((1-mu)/5)**2
        for case,rate in [('low',.2),('mid',.5),('high',.8)]:
            base=seed+'/'+case
            k=sum(int(u<rate or a==b) for u,(a,b) in zip(toss,pair))
            r=max(0.,min(1.,1-(4096-k)/4096/(1-chance)))
            saved=raw['records'][case]
            assert abs(r-saved['rate'])<1e-12
            copied={i for i,t in enumerate(gate) if t<rate}
            unknown=[i for i,(a,b,c) in enumerate(orig) if a==b or i in copied]
            s={m:{} for m in ('order','joint','value','preserve')}
            for i in unknown:
                eq,val=estimates[i]
                independent=1-r/(r+(1-r)*eq)
                for m,z in zip(s,(0,independent*(val+.25),independent*val,independent)):
                    s[m][i]=round(z*1e8)
            decisions=[]
            for i,(_,b,c) in enumerate(orig):
                bv=row(probs[i][1],b)
                cv=row(probs[i][2],c)
                decisions.append([answer(cv),answer([v*w for v,w in zip(bv,cv)])])
            initial=[d[0 if i in s['order'] else 1][0] for i,d in enumerate(decisions)]
            for m,ranking in s.items():
                order=sorted(unknown,key=lambda i:(-ranking[i],i))
                assert saved['orders'][m]==order
                for budget in (0,1,2,4):
                    key=base+'/'+str(budget)
                    rec=rows[key][m]
                    asked=order[:len(order)*budget//4]
                    assert rec['asked']==asked and rec['replies']==[int(i in copied) for i in asked]
                    allowed=set(asked)-copied
                    z=dict(n=len(asked),kept=0,lost=0,leaks=0,right=0,wrong=0,skip=0,
                           cost=0,loss4=0,repair=0,damage=0)
                    for i,v in enumerate(y):
                        use=i in allowed or i not in ranking
                        act,p=decisions[i][int(use)]
                        u,q,mask=rec['acts'][i]
                        assert u==act and mask==(6 if use else 4) and abs(q/1e7-p)<5.001e-8
                        if i in copied:
                            z['leaks']+=int(use)
                        else:
                            z['kept' if use else 'lost']+=1
                        z['right' if act==v else 'skip' if act==-1 else 'wrong']+=1
                        z['cost']+=1 if act==-1 else 4 if act!=v else 0
                        z['repair']+=int(initial[i] not in (-1,v) and act==v)
                        z['damage']+=int(initial[i]==v and act not in (-1,v))
                    z['loss4']=z['cost']*4+z['lost']
                    groups.setdefault(key,{})[m]=z
                    checks[key+'/'+m]=not z['leaks'] and (budget<4 or z['lost']==0)
            g=groups[base+'/2']
            v=g['joint']
            checks[base+'/benefit']=v['loss4']<g['order']['loss4'] and v['loss4']<groups[base+'/0']['joint']['loss4']
            checks[base+'/trade']=all(v['loss4']/g[m]['loss4']<=1.03 for m in ('value','preserve'))
            checks[base+'/kept']=v['kept']/g['preserve']['kept']>=.95
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Checked 36-way expectation, question order, reply masks, decisions and budgets.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
