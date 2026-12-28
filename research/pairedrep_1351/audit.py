"""Independent scalar accounting with vectorized all-candidate enumeration."""
from pathlib import Path
import sys
import math
import numpy as np
from train import ROOT,read,fingerprint
GRID=(0.,.08,.16,.24)


def inputs(rng,n):
    x=rng.random((n,3))
    cue=sum((rng.random((n,3))<x).astype(int) for _ in range(8))
    return cue,x*[.125,.4,.4]+[.75,.5,.5]


def schedule(u):
    rng=np.random.default_rng(u+100000)
    ids=rng.permutation(4)[:2]
    lo,hi=rng.integers(12,21,size=2),rng.integers(40,49,size=2)
    slots={int(i):(int(a),int(b)) for i,a,b in zip(ids,lo,hi)}
    return [slots.get(i//32,(100,100)) for i in range(128)]


def stream(u,k,slots):
    rng=np.random.default_rng(u)
    rate=rng.integers(2,size=128)*.16
    high=rng.integers(2,size=128)
    result=[]
    for t in range(64):
        cue,p=inputs(rng,128)
        for i,(lo,hi) in enumerate(slots):
            if lo<=t<hi:
                p[i,1]=1.4-p[i,1]
        truth=rng.integers(k,size=128).tolist()
        correct=rng.random((128,3))<p
        offsets=rng.integers(1,k,size=(128,3))
        copy=rng.random(128)<np.where(high,.9,.02)
        x=[]
        for i,v in enumerate(truth):
            obs=[v if correct[i,j] else (v+int(offsets[i,j]))%k for j in range(3)]
            if copy[i]:
                obs[2]=obs[1]
            x.append(obs)
        result.append((p.tolist(),x,truth,copy.tolist(),cue.tolist()))
        high=(high+(rng.random(128)<rate))%2
    return result


def advance(state,z,item=None):
    if item is None:
        l=h=1.
    else:
        ok,match,c,k=item
        q=c if ok else (1-c)/(k-1)
        l=z['l']+(1-z['l'])*q
        h=z['h']+(1-z['h'])*q
        if not match:
            l,h=1-l,1-h
    pairs=[]
    for (a,b),r in zip(state,GRID):
        u,v=a*l,b*h
        pairs.append(((1-r)*u+r*v,(1-r)*v+r*u))
    norm=sum(u+v for u,v in pairs)
    return [(u/norm,v/norm) for u,v in pairs]


def forecast(state,z):
    return sum(u*z['l']+v*z['h'] for u,v in state)


def decision(v,p,k,r):
    def likely(j,y):
        return p[j] if v[j]==y else (1-p[j])/(k-1)
    weights=[likely(0,y)*likely(1,y)*((1-r)*likely(2,y)+r*int(v[2]==v[1])) for y in range(k)]
    top=max(weights)
    prob=top/sum(weights)
    return weights.index(top) if round(prob*1e7)>=7500000 else -1,prob


def enumeration(p,r,k):
    # Sum over every ordered report pair for each truth.
    a,b,c=np.array(p).T
    prob=np.asarray(r)
    identity=np.eye(k)
    mass=[]
    for y in range(k):
        prior=a if y==0 else (1-a)/(k-1)
        bu=np.where(np.arange(k)==y,b[:,None],(1-b[:,None])/(k-1))
        cv=np.where(np.arange(k)==y,c[:,None],(1-c[:,None])/(k-1))
        conditional=(1-prob[:,None,None])*cv[:,None,:]+prob[:,None,None]*identity
        mass.append(prior[:,None,None]*bu[:,:,None]*conditional)
    weights=np.array(mass)
    w=weights.sum(0)
    peak=weights.max(0)
    loss=np.where(np.rint(peak/w*1e7)>=7500000,4*(w-peak),w)
    return np.rint((4*(1-a)-loss.sum((1,2)))*1e7).astype(int).tolist()


def audit_world(data,slots,params,cal,k,records):
    costs={}
    errors={'G':0,'F':0}
    n=false=0
    phase=[[] for _ in range(4)]
    z=params['z']
    hazard=cal['hazard']
    base=np.array(params['weights'])[:,None]*[1-z['frac'],z['frac']]
    table=np.asarray(cal['table'])
    alt=np.asarray(cal['other'])
    for pick in ('G','F','O'):
        state=np.tile(base,(128,1,1))
        rstate=np.zeros(4)
        w=np.zeros(9)
        counts=np.zeros(9)
        for m in (('G','F') if pick!='O' else ('O',)):
            costs[pick+m if pick!='O' else pick]=dict(repair=0,damage=0,wrong=0,skip=0,cost=0)
        def shift(r):
            return hazard+(1-2*hazard)*r
        def drift(s):
            q=np.array(GRID)[None,:]
            return np.stack([(1-q)*s[:,:,0]+q*s[:,:,1],(1-q)*s[:,:,1]+q*s[:,:,0]],2)
        for t in range(64):
            record=records[pick][t]
            if t>=2:
                _,prior,label,_,features=data[t-2]
                old=records[pick][t-2]['idx']
                rstate=shift(rstate)
                w*=.85
                counts*=.85
                for i in old:
                    cue=features[i][1]
                    ok=prior[i][1]==label[i]
                    w[cue]+=int(ok)
                    counts[cue]+=1
                    f,g=table[1,cue],alt[cue]
                    if not ok:
                        f,g=1-f,1-g
                    j=i//32
                    rstate[j]=rstate[j]*g/((1-rstate[j])*f+rstate[j]*g)
                    c=table[2,features[i][2]]
                    match=prior[i][1]==prior[i][2]
                    q=c if ok else (1-c)/(k-1)
                    lik=np.array([z['l']+(1-z['l'])*q,z['h']+(1-z['h'])*q])
                    state[i]*=lik if match else 1-lik
                    state[i]/=state[i].sum()
                state=drift(state)
            true,x,y,_,cue=data[t]
            r=(drift(state) if t else state).sum(1)@np.array([z['l'],z['h']])
            normal=table[np.arange(3),np.array(cue)]
            other=normal.copy()
            gate=shift(shift(rstate)) if t else shift(rstate)
            bins=np.array(cue)[:,1]
            if pick=='O':
                other[:,1]=(8*normal[:,1]+w[bins])/(8+counts[bins])
            else:
                h=np.repeat(gate,32)
                other[:,1]=h*alt[bins]+(1-h)*normal[:,1]
            if pick=='G':
                assert record['regime']==[int(v>=.5) for v in gate]
                for j,v in enumerate(gate):
                    phase[j].append(v>=.5)
                    false+=int(slots[j*32][0]==100 and v>=.5)
                for i,(_,stop) in enumerate(slots):
                    if t>=stop+8:
                        n+=1
                    for m,s in [('G',other),('F',normal)]:
                        estimate=record[m+'p'][i]
                        assert abs(estimate/1e7-s[i,1])<5.001e-8
                        if t>=stop+8:
                            errors[m]+=(estimate-round(true[i][1]*1e7))**2
            gains=enumeration(normal if pick=='F' else other,r,k)
            idx=sorted(range(128),key=lambda i:-gains[i])[:32]
            assert idx==record['idx']
            for m in (('G','F') if pick!='O' else ('O',)):
                actions=[v[0] for v in x]
                for j,i in enumerate(idx):
                    act=decision(x[i],normal[i] if m=='F' else other[i],k,r[i])[0]
                    assert act==record[m][j]
                    actions[i]=act
                s=costs[pick+m if pick!='O' else pick]
                for i,act in enumerate(actions):
                    bad=x[i][0]!=y[i]
                    if act<0:
                        s['skip']+=1
                        s['cost']+=1
                    elif act!=y[i]:
                        s['wrong']+=1
                        s['cost']+=4
                        s['damage']+=int(not bad)
                    elif bad:
                        s['repair']+=1
    lag=dict(change=[],back=[])
    for j in range(4):
        a,b=slots[j*32]
        if a==100:
            continue
        for key,lo,hi,want in [('change',a,b,True),('back',b,64,False)]:
            delay=next((t-lo for t in range(lo,hi-1) if phase[j][t]==phase[j][t+1]==want),-1)
            lag[key].append(delay)
    return dict(scores=costs,errors=errors,restored=n,false=false,lag=lag)


def audit(root):
    assert read(root/'fit.json')==dict(seeds=[3761510,4761510],widths=[6,8],count=16)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==64
    checks={}
    groups={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        params=read(ROOT.parent/'pairmemory_1346'/'results'/(seed+'.json.gz'))['model']
        cal=read(ROOT.parent/'regimes_1350'/'results'/(seed+'.json.gz'))['cal']
        assert raw['model']==fingerprint(cal)
        for k,u in ((6,3761510),(8,4761510)):
            key=f'{seed}/{k}'
            block=[]
            for j in range(16):
                slots=schedule(u+j)
                data=stream(u+j,k,slots)
                rec=audit_world(data,slots,params,cal,k,raw['records'][f'{k}/{j}'])
                assert rec==rows[f'{key}/{j}']
                block.append(rec)
            totals={m:sum(v['scores'][m]['cost'] for v in block) for m in ('GG','GF','FG','FF','O')}
            errors={m:sum(v['errors'][m] for v in block) for m in ('G','F')}
            diffs=[v['scores']['GF']['cost']-v['scores']['GG']['cost'] for v in block]
            n=16-diffs.count(0)
            wins=sum(x>0 for x in diffs)
            mass=[1]
            for _ in range(n):
                mass=[a+b for a,b in zip(mass+[0],[0]+mass)]
            tail=sum(mass[:n-wins+1])
            groups[key]=dict(totals=totals,errors=errors,wins=wins,losses=n-wins,tail=tail,denom=sum(mass),
                    restored=sum(v['restored'] for v in block),false=sum(v['false'] for v in block),
                    within=sum(v['errors']['G']/v['errors']['F']<=1.5 for v in block),
                    lag={s:sum([v['lag'][s] for v in block],[]) for s in ('change','back')})
            for m in ('GF','FF','O'):
                checks[key+'/'+m]=totals[m]-totals['GG']>0
            checks[key+'/sign']=tail/sum(mass)<=.05
            checks[key+'/return']=errors['G']/errors['F']<=1.5
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Independently checked delayed reports, schedules, both readouts and paired statistics.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
