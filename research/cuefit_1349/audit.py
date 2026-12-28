"""Independent calibration, clock replay, full value enumeration and accounting."""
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


def calibration(seed):
    rng=np.random.default_rng(int(seed)+1900000)
    cue,p=inputs(rng,65536)
    success=rng.random((65536,3))<p
    table=[]
    for j in range(3):
        result=[]
        for v in range(9):
            selected=success[cue[:,j]==v,j]
            result.append((1+int(selected.sum()))/(2+len(selected)))
        table.append(result)
    return dict(table=table,mean=[(int(x.sum())+1)/65538 for x in success.T])


def stream(u,k,case):
    rng=np.random.default_rng(u)
    rate=rng.integers(2,size=128)*.16
    high=rng.integers(2,size=128)
    result=[]
    for t in range(64):
        cue,p=inputs(rng,128)
        if t>=32 and case=='reverse':
            p[:,1]=1.4-p[:,1]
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


def verify_case(methods,snaps,data,cal,params,k):
    z=params['z']
    initial=[(w*(1-z['frac']),w*z['frac']) for w in params['weights']]
    g={}
    locked=[]
    for m in ('online','frozen','mean','locked','ideal'):
        state=[initial]*128
        rec=methods[m]
        snap=snaps[m]
        assert rec['rows'][:32]==snap['prefix']
        stats={period:dict(repair=0,damage=0,net=0,withdraw=0,lost=0,cost=0,baseline=0,squared=0)
               for period in ('early','late','onset','end')}
        requested=[]
        predicted=[]
        wins=[0.]*9
        counts=[0.]*9
        for t in range(66):
            if t>=2:
                _,x,y,_,cue=data[t-2]
                seen=set(requested[t-2])
                if m=='online':
                    wins=[a*.85 for a in wins]
                    counts=[a*.85 for a in counts]
                    for i in seen:
                        b=cue[i][1]
                        counts[b]+=1
                        wins[b]+=int(x[i][1]==y[i])
                for i in range(128):
                    v=(x[i][1]==y[i],x[i][1]==x[i][2],predicted[t-2][i][2],k) if i in seen else None
                    state[i]=advance(state[i],z,v)
            if t>=64:
                continue
            true,x,y,echo,cue=data[t]
            p=[]
            for i in range(128):
                probs=[cal['table'][j][cue[i][j]] for j in range(3)]
                if m=='online':
                    b=cue[i][1]
                    probs[1]=(8*probs[1]+wins[b])/(8+counts[b])
                p.append(true[i] if m=='ideal' else cal['mean'] if m=='mean' else probs)
            predicted.append(p)
            r=[forecast(advance(s,z) if t else s,z) for s in state]
            if m=='locked':
                idx=locked[t]
            else:
                gains=enumeration(p,r,k)
                idx=sorted(range(128),key=lambda i:-gains[i])[:32]
            if m=='online':
                locked.append(idx)
            requested.append(idx)
            result=rec['rows'][t]
            assert result['idx']==idx and len(result['values'])==32
            answers=[v[0] for v in x]
            for i,(out,top) in zip(idx,result['values']):
                act,prob=decision(x[i],p[i],k,r[i])
                assert out==act and abs(prob-top/1e7)<5.001e-8
                answers[i]=act
            names=['early'] if t<32 else ['late']
            if 32<=t<40:
                names.append('onset')
            if t>=48:
                names.append('end')
            for i,act in enumerate(answers):
                assert abs(result['forecasts'][i]/1e7-r[i])<5.001e-8
                assert abs(result['estimate'][i]/1e7-p[i][1])<5.001e-8
                for name in names:
                    s=stats[name]
                    s['squared']+=(result['estimate'][i]-round(true[i][1]*1e7))**2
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
                assert body['clock']==32 and body['done']==30 and body['received']==960
                assert np.max(abs(np.array(state)-body['state']))<1e-11
                assert max(abs(a-b) for a,b in zip(body['wins'],wins))<1e-10
                assert max(abs(a-b) for a,b in zip(body['total'],counts))<1e-10
                assert len(body['pending'])==2
                for j,item in enumerate(body['pending'],30):
                    assert item['ids']==requested[j] and item['time']==j
                    assert item['match']==[data[j][1][i][1]==data[j][1][i][2] for i in requested[j]]
                    assert item['confidence']==[predicted[j][i][2] for i in requested[j]]
                    assert item['cue']==[data[j][4][i][1] for i in requested[j]]
        assert rec['received']==2048
        for name,s in stats.items():
            s.update(net=s['repair']-s['damage'])
            g.setdefault(name,{})[m]=s
    return g


def audit(root):
    assert read(root/'fit.json')==dict(seeds=[2761493,2761494],widths=[6,8],count=128,length=64)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==8
    checks={}
    groups={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        params=read(ROOT.parent/'pairmemory_1346'/'results'/(seed+'.json.gz'))['model']
        cal=calibration(seed)
        assert raw['cal']==cal and raw['params']==fingerprint(params)
        for k,u in ((6,2761493),(8,2761494)):
            for case in ('steady','reverse'):
                key=f'{seed}/{k}/{case}'
                g=verify_case(rows[key],raw['records'][str(k)],stream(u,k,case),cal,params,k)
                groups[key]=g
                late,end=g['late'],g['end']
                r=late['online']
                checks[key+'/net']=r['repair']>r['damage']
                checks[key+'/prior']=r['cost']<r['baseline']
                if case=='steady':
                    checks[key+'/stable']=r['cost']/late['frozen']['cost']<=1.03
                else:
                    for m in ('frozen','mean','locked'):
                        checks[key+'/'+m]=r['cost']<late[m]['cost']
                    checks[key+'/half']=end['online']['squared']/end['frozen']['squared']<=.5
                    checks[key+'/mean_error']=end['online']['squared']<end['mean']['squared']
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified calibration, delayed learning, enumeration, actions and losses.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
