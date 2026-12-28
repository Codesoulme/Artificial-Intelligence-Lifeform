"""Independent scalar filtering with delayed evidence from selected sources."""
from pathlib import Path
import sys
import math
import numpy as np
from train import ROOT,read,fingerprint
GRID=(0.,.08,.16,.24)


def stream(u,k):
    rng=np.random.default_rng(u)
    rate=rng.integers(2,size=128)*.16
    high=rng.integers(2,size=128)
    result=[]
    for t in range(64):
        p=rng.random((128,3))*[.125,.4,.4]+[.75,.5,.5]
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
        result.append((p.tolist(),x,truth,copy.tolist()))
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


def rank(p,r,w):
    a,b,c=p
    l,h=sorted((b,c))
    x=1-a
    f=[1,x,l,h,l*h,x*l,x*h,x*l*h,l*l,h*h,x*x]
    return round(math.fsum(q*v for q,v in zip(f,w))*(1-r)*1e7)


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


def audit(root):
    assert read(root/'fit.json')==dict(seeds=[2761483,2761484],widths=[6,8],count=128,length=64)
    rows=read(root/'decisions.json.gz')
    checks={}
    groups={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        params=read(ROOT.parent/'pairmemory_1346'/'results'/(seed+'.json.gz'))['model']
        assert raw['params']==fingerprint(params)
        z=params['z']
        initial=[(w*(1-z['frac']),w*z['frac']) for w in params['weights']]
        for k,u in ((6,2761483),(8,2761484)):
            key=seed+'/'+str(k)
            g=groups[key]={}
            data=stream(u,k)
            methods=rows[key]
            locked={}
            costs={}
            links={'cost_blind':'cost','blank_read':'blank','legacy_blind':'legacy'}
            for m in ('cost','explore','legacy','base_old','blank','cost_blind','legacy_blind','blank_read'):
                locked[m]=[]
                costs[m]=[]
                state=[initial]*128
                rec=methods[m]
                snap=raw['records'][str(k)][m]
                assert rec['rows'][:32]==snap['prefix']
                stats={}
                frequencies={}
                for period in ('early','late','all'):
                    stats[period]=dict(repair=0,damage=0,net=0,withdraw=0,lost=0,cost=0,baseline=0,squared=0)
                    frequencies[period]=[0]*128
                requested=[]
                for t in range(66):
                    if t>=2:
                        p,x,y,_=data[t-2]
                        seen=set(requested[t-2])
                        for i in range(128):
                            v=(x[i][1]==y[i],x[i][1]==x[i][2],p[i][2],k) if i in seen else None
                            state[i]=advance(state[i],z,v)
                    if t>=64:
                        continue
                    p,x,y,echo=data[t]
                    r=[forecast(advance(s,z) if t else s,z) for s in state]
                    if m in ('base_old','blank','cost_blind','legacy_blind'):
                        r=[forecast(initial,z)]*128
                    if m in links:
                        idx=locked[links[m]][t]
                    elif m in ('legacy','base_old'):
                        idx=sorted(range(128),key=lambda i:-rank(p[i],r[i],params['policy']['coef']))[:32]
                    else:
                        gains=enumeration(p,r,k)
                        fixed=[(4*t+j)%128 for j in range(4)] if m=='explore' else []
                        idx=(fixed+sorted([i for i in range(128) if i not in fixed],key=lambda i:-gains[i]))[:32]
                    locked[m].append(idx)
                    requested.append(idx)
                    result=rec['rows'][t]
                    assert result['idx']==idx
                    answers=[v[0] for v in x]
                    for i,(out,top) in zip(idx,result['values']):
                        act,prob=decision(x[i],p[i],k,r[i])
                        assert out==act and abs(prob-top/1e7)<5.001e-8
                        answers[i]=act
                    costs[m].extend(1 if act<0 else 4*int(act!=y[i]) for i,act in enumerate(answers))
                    for span in ('all','early' if t<32 else 'late'):
                        s=stats[span]
                        for i in idx:
                            frequencies[span][i]+=1
                        for i,act in enumerate(answers):
                            forecast_int=result['forecasts'][i]
                            assert abs(forecast_int/1e7-r[i])<5.001e-8
                            s['squared']+=(forecast_int-10000000*int(echo[i]))**2
                            old=x[i][0]==y[i]
                            s['baseline']+=0 if old else 4
                            s['cost']+=1 if act<0 else 4*int(act!=y[i])
                            if act<0:
                                s['lost' if old else 'withdraw']+=1
                            elif old and act!=y[i]:
                                s['damage']+=1
                            elif not old and act==y[i]:
                                s['repair']+=1
                    if t==31:
                        body=snap['state']
                        assert body['clock']==32 and body['done']==30
                        assert np.max(abs(np.array(state)-body['state']))<1e-11
                        assert body['received']==sum(map(len,requested[:30]))
                        assert len(body['pending'])==2
                        for j,item in enumerate(body['pending'],30):
                            assert set(item)=={'time','ids','match','confidence'}
                            assert item['ids']==requested[j] and item['time']==j
                            assert item['match']==[data[j][1][i][1]==data[j][1][i][2] for i in requested[j]]
                            assert item['confidence']==[data[j][0][i][2] for i in requested[j]]
                assert rec['received']==sum(map(len,requested))
                for name,s in stats.items():
                    freq=frequencies[name]
                    s.update(net=s['repair']-s['damage'],never=freq.count(0),least=min(freq),most=max(freq))
                    g.setdefault(name,{})[m]=s
            g['paired']={}
            for m in ('blank','base_old','legacy','explore','cost_blind','blank_read'):
                differences=[v-u for v,u in zip(costs['cost'],costs[m])]
                g['paired'][m]=dict(better=sum(x<0 for x in differences),worse=sum(x>0 for x in differences),
                                  tied=differences.count(0),delta=sum(differences))
            full=g['all']
            v=full['cost']
            for m in ('blank','base_old','legacy'):
                checks[key+'/'+m]=sum(costs['cost'])<sum(costs[m])
            checks[key+'/prior']=v['cost']<v['baseline']
            checks[key+'/late']=sum(costs['cost'][4096:])<sum(costs['cost_blind'][4096:])
            checks[key+'/net']=v['net']>0 and v['net']>=.7*full['legacy']['net']
            checks[key+'/cover']=v['least']>=1
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified delayed receipts, restart state, scalar actions and losses.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
