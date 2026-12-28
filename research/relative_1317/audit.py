"""Reconstruct individual events, three streams, prefix ambiguity and costs."""
from pathlib import Path
from collections import Counter
from itertools import product
import sys
import numpy as np
from train import read,ROOT,courses,fit_model,estimate


def stream(row,lag):
    v,kind,i,j=row
    jumps=[[],[4],[5],[6],[4,6],[5,7]][kind]
    y=''.join(str((v+sum(q<=t for q in jumps))%2) for t in range(1-lag,13))
    def corrupt(u):
        a=list(y)
        if u:
            start=lag+2+(u-1)//2
            for p in range(start,start+2-u%2):
                a[p]=str(1-int(a[p]))
        return ''.join(a)
    return corrupt(i),corrupt(j),y


def check_training(seed):
    src=np.random.default_rng(seed)
    other=np.random.default_rng(seed)
    for rng in (src,other):
        rng.normal(0,.15,(15,12))
        rng.normal(0,.15,13)
    rates=estimate(src)
    cals=list(zip(*(other.integers(k,size=8192).tolist() for k in (2,6,13,13))))
    readings=[stream(r,0) for r in cals]
    for i,rate in enumerate(rates):
        assert 0<=rate<.5
        assert abs(sum(a[i]!=b[i] for a,b,_ in readings)/8192-2*rate*(1-rate))<1e-12
    for _ in range(600):
        expected=courses(src,rates)
        samples=list(zip(*(other.integers(k,size=128).tolist() for k in (2,6,13,13,13))))
        values=[(*stream(row[:4],0),stream((row[0],row[1],row[4],0),0)[0]) for row in samples]
        a,b,y,c=np.asarray([[[int(v) for v in z] for z in seq] for seq in values]).transpose(1,2,0)
        for m,(x,target,e) in expected.items():
            assert np.array_equal(e,rates) and np.array_equal(target,(c^a[0])[:10])
            for j,(left,right,_,_) in enumerate(values):
                assert x[:,j].tolist()==encode(left,right,m)[:10]


def encode(left,right,m):
    base=left[0]
    first=None
    out=[]
    for a,b in zip(left,right):
        u,v=int(a!=base),int(b!=base)
        if u!=v and first is None:
            first=u
        flag=0 if u==v or 'pool' in m else (1 if first==u else -1)
        out.append([u+v,int(u!=v),flag,int('clock' in m)])
    return out


def floor(seq,m):
    counts=Counter()
    for a,b,y in seq:
        u=''.join(str(int(v!=a[0])) for v in a)
        v=''.join(str(int(v!=a[0])) for v in b)
        for i in range(len(y)-10,len(y)):
            x,z=sorted((u[:i+1],v[:i+1]))
            if 'clock' not in m:
                removed=len(z)-len(z.lstrip('0'))
                x,z=x[removed:],z[removed:]
            obs=(x,z) if 'track' in m else merge(x,z)
            counts[obs,y[i]!=a[0]]+=1
    return sum(min(4*counts[k,False],4*counts[k,True],counts[k,False]+counts[k,True])
               for k in {obs for obs,bit in counts})


def verify(wv,key,reading,m):
    w,v=wv
    h=np.zeros(12)
    left=''.join(str(int(c)//2) for c in key)
    right=''.join(str(int(c)%2) for c in key)
    encoded=encode(left,right,m)
    assert encoded==encode(right,left,m)
    z=[]
    for features in encoded:
        h=np.tanh(w[:12].T@h+w[12:].T@features)
        p=.5+.5*np.tanh(.5*(v[-1]+v[:-1]@h))
        z.append(1-p if left[0]=='1' else p)
    assert len(z)==len(reading) and np.allclose(z,reading,rtol=0,atol=1e-10)


def pack(a,b):
    return ''.join(str(2*int(x)+int(y)) for x,y in zip(a,b))


def merge(a,b):
    return ''.join(str(int(x)+int(y)) for x,y in zip(a,b))


def summarize(actions,gold,category):
    out={}
    for k in ['all','first','second','other']:
        ids=category>=0 if k=='all' else category==['other','first','second'].index(k)
        vals=actions[ids]
        size=len(vals)
        correct=int((vals==gold[ids]).sum())
        skip=int((vals==-1).sum())
        bad=size-correct-skip
        out[k]=dict(total=size,correct=correct,wrong=bad,defer=skip,cost=4*bad+skip)
    return out


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    assert fit==list(map(list,product(range(2),range(6),range(13),range(13))))
    assert len(rows)==8
    groups={}
    checks={}
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        check_training(int(seed))
        params,trace=fit_model(int(seed))
        assert data['trace']==trace and set(params)=={'track','pool','track_clock','pool_clock'}
        for lag in (0,8):
            streams=[stream(r,lag) for r in fit]
            observed={pack(a,b) for a,b,y in streams}|{pack(a,a) for a,b,y in streams}
            old=read(ROOT.parent/'fusion_1316'/'results'/(seed+'.json.gz'))['records'][str(lag)]['corrected']
            scores=data['records'][str(lag)]
            for m,w in params.items():
                rec=scores[m]
                assert set(rec)==observed
                known={}
                for s,out in rec.items():
                    verify(w,s,out,m)
                    for i,p in enumerate(out):
                        assert abs(known.setdefault(s[:i+1],p)-p)<1e-12
            prefix=f'{seed}/{lag}/'
            for mode in ('independent','shared'):
                key=prefix+mode
                seq=streams if mode=='independent' else [(a,a,y) for a,b,y in streams]
                bounds={m:floor(seq,m) for m in params}
                base=read(ROOT.parent/'fusion_1316'/'results/score.json')['groups'][key]['bounds']
                assert bounds['track_clock']==base['cost'] and bounds['pool_clock']==base['symmetric']
                shift={}
                keys={pack(a,b) for a,b,y in seq}
                for m in params:
                    shift[m]=max(abs(p-q) for k in keys for p,q in zip(scores[m][k][-10:],data['records']['0'][m][k[lag:]][-10:]))
                assert rows[key]['shift']==shift
                assert rows[key]['bounds']==bounds
                gold=np.array([[int(v) for v in y[-10:]] for a,b,y in seq])
                kinds=np.asarray([[2 if y[i-1]!=y[i-2] else int(y[i]!=y[i-1]) for i in range(len(y)-10,len(y))] for a,b,y in seq])
                methods={}
                for m,actions in rows[key]['acts'].items():
                    expected=[]
                    for a,b,y in seq:
                        out=[]
                        joint=pack(a,b)
                        pair=merge(a,b)
                        for i in range(len(a)-10,len(a)):
                            if m=='agree':
                                p=int(a[i]) if a[i]==b[i] else -1
                            elif m=='last':
                                p=int(a[i])
                            else:
                                val=old[pair][i] if m=='fusion' else scores[m][joint][i]
                                p=1 if val>=.75 else 0 if val<=.25 else -1
                            out.append(p)
                        expected.append(out)
                    assert actions==expected
                    methods[m]=summarize(np.array(expected),gold,kinds)
                assert len(methods)==7
                for m in params:
                    assert methods[m]['all']['cost']>=bounds[m]
                groups[key]=dict(methods=methods,bounds=bounds,shift=shift)
                checks[prefix+'stable/'+mode]=(shift['track']<1e-12 and
                    rows[key]['acts']['track']==rows[seed+'/0/'+mode]['acts']['track'])
            independent=groups[prefix+'independent']['methods']
            total=independent['track']['all']['cost']
            baseline=independent['agree']['all']['cost']
            best=groups[prefix+'independent']['bounds']['track_clock']
            checks[prefix+'better']=all(total<independent[k]['all']['cost'] for k in ('pool','fusion'))
            checks[prefix+'gap']=baseline-total>=total-best
            copy=groups[prefix+'shared']['methods']
            checks[prefix+'copy']=copy['track']['all']['cost']<=copy['last']['all']['cost']
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified streams, supervised targets, prefix bounds, costs and current decisions.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
