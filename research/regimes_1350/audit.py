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


def verify_training(seed,cal):
    normal=calibration(seed)
    assert normal['table']==cal['table'] and normal['mean']==cal['mean']
    rng=np.random.default_rng(int(seed)+2100000)
    x=rng.random(65536)
    cue=sum((rng.random(65536)<x).astype(int) for _ in range(8))
    hits=rng.random(65536)<.9-.4*x
    alt=[(int(hits[cue==i].sum())+1)/(2+int((cue==i).sum())) for i in range(9)]
    assert alt==cal['other']
    rng=np.random.default_rng(int(seed)+2200000)
    status=np.add.accumulate((rng.random((48,1024))<.03).astype(int),axis=0)%2
    x=rng.random((48,1024,8))
    cue=sum((rng.random(x.shape)<x).astype(int) for _ in range(8))
    ok=rng.random(x.shape)<np.where(status[:,:,None],.9-.4*x,.5+.4*x)
    likelihood=[]
    for vec in (normal['table'][1],alt):
        p=np.array(vec)[cue]
        likelihood.append(np.where(ok,p,1-p).prod(axis=2))
    grid=[0.,.005,.01,.02,.04,.08,.16,.32]
    scores=[]
    for h in grid:
        b=np.zeros(1024)
        total=0.
        for row0,row1 in zip(*likelihood):
            w=h+(1-2*h)*b
            joint=row1*w
            norm=joint+row0*(1-w)
            b=joint/norm
            total+=float(np.log(norm).sum())
        scores.append(total)
    assert max(abs(a-b) for a,b in zip(scores,cal['scores']))<1e-6
    assert grid[scores.index(max(scores))]==cal['hazard']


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


def verify_case(methods,snaps,data,cal,params,k,slots):
    z=params['z']
    initial=[(w*(1-z['frac']),w*z['frac']) for w in params['weights']]
    g={}
    locked=[]
    for m in ('group','global','online','frozen','locked','informed'):
        state=[initial]*128
        rec=methods[m]
        snap=snaps[m]
        assert rec['rows'][:32]==snap['prefix']
        stats={period:dict(n=0,repair=0,damage=0,net=0,withdraw=0,lost=0,cost=0,baseline=0,squared=0)
               for period in ('all','steady','changed','onset','settled','back','returning','restored')}
        rstate=[0.]*4
        hazard=cal['hazard']
        def shift(v):
            return hazard+(1-2*hazard)*v
        requested=[]
        predicted=[]
        wins=[0.]*9
        counts=[0.]*9
        for t in range(66):
            if t>=2:
                _,x,y,_,cue=data[t-2]
                seen=set(requested[t-2])
                if m in ('group','global'):
                    for group in range(4):
                        b=shift(rstate[group])
                        f=1-b
                        for i in requested[t-2]:
                            if m=='group' and i//32!=group:
                                continue
                            q=cue[i][1]
                            normal=cal['table'][1][q]
                            alt=cal['other'][q]
                            hit=x[i][1]==y[i]
                            b*=alt if hit else 1-alt
                            f*=normal if hit else 1-normal
                        rstate[group]=b/(b+f)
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
                if m in ('group','global','informed'):
                    h=shift(rstate[i//32])
                    if t:
                        h=shift(h)
                    if m=='informed':
                        h=float(slots[i][0]<=t<slots[i][1])
                    probs[1]=(1-h)*probs[1]+h*cal['other'][cue[i][1]]
                p.append(probs)
            predicted.append(p)
            r=[forecast(advance(s,z) if t else s,z) for s in state]
            if m=='locked':
                idx=locked[t]
            else:
                gains=enumeration(p,r,k)
                idx=sorted(range(128),key=lambda i:-gains[i])[:32]
            if m=='group':
                locked.append(idx)
            requested.append(idx)
            result=rec['rows'][t]
            assert result['idx']==idx and len(result['values'])==32
            answers=[v[0] for v in x]
            for i,(out,top) in zip(idx,result['values']):
                act,prob=decision(x[i],p[i],k,r[i])
                assert out==act and abs(prob-top/1e7)<5.001e-8
                answers[i]=act
            for i,act in enumerate(answers):
                lo,hi=slots[i]
                names=['all']
                if lo==100:
                    names.append('steady')
                elif lo<=t<hi:
                    names.extend(['changed','onset' if t<lo+8 else 'settled'])
                elif hi<=t:
                    names.extend(['back','returning' if t<hi+8 else 'restored'])
                assert abs(result['forecasts'][i]/1e7-r[i])<5.001e-8
                assert abs(result['estimate'][i]/1e7-p[i][1])<5.001e-8
                for name in names:
                    s=stats[name]
                    s['n']+=1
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
                assert max(abs(b-rstate[j]) for j,(a,b) in enumerate(body['regime']))<1e-10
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
    assert read(root/'fit.json')==dict(seeds=[2761503,2761504],widths=[6,8],count=128,length=64)
    rows=read(root/'decisions.json.gz')
    assert len(rows)==4
    checks={}
    groups={}
    for seed in ('282000','283000'):
        raw=read(root/(seed+'.json.gz'))
        params=read(ROOT.parent/'pairmemory_1346'/'results'/(seed+'.json.gz'))['model']
        cal=raw['cal']
        verify_training(seed,cal)
        assert raw['params']==fingerprint(params)
        for k,u in ((6,2761503),(8,2761504)):
            key=f'{seed}/{k}'
            slots=schedule(u)
            g=verify_case(rows[key],raw['records'][str(k)],stream(u,k,slots),cal,params,k,slots)
            groups[key]=g
            r=g['all']['group']
            checks[key+'/net']=r['repair']>r['damage']
            checks[key+'/cost']=all(r['cost']<d for d in (r['baseline'],g['all']['online']['cost'],g['all']['locked']['cost']))
            checks[key+'/adapt']=all(g['changed']['group']['squared']<g['changed'][m]['squared'] for m in ('global','online'))
            checks[key+'/stable']=g['steady']['group']['squared']<g['steady']['online']['squared']
            checks[key+'/retain']=g['steady']['group']['cost']/g['steady']['frozen']['cost']<=1.03
            checks[key+'/return']=g['restored']['group']['squared']/g['restored']['frozen']['squared']<=1.5
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified transitions, calibration, filtering, timing, individual decisions and group losses.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
