"""Replay training targets from the raw events and group identical observation prefixes."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read,fit_model,draw,courses


def scenario(v,events,n):
    observations=[]
    truth=[]
    for t in range(1,n+1):
        y=(v+sum(d==3 and a<=t for a,d in events))%2
        flip=sum(d<3 and a<=t<a+d for a,d in events)%2
        truth.append(y)
        observations.append(int(y!=flip))
    return observations,truth


def check_batches(seed):
    a=np.random.default_rng(seed)
    b=np.random.default_rng(seed+61314)
    a.normal(0,.15,(14,12))
    a.normal(0,.15,13)
    c=np.random.default_rng(seed)
    c.normal(0,.15,(14,12))
    c.normal(0,.15,13)
    d=np.random.default_rng(seed+61314)
    for _ in range(600):
        data=courses(a,b)
        init,start,kind=draw(c)
        x=d.integers(2,size=128)
        r=d.integers(3,6,size=128)
        h=r+d.integers(2,5,size=128)
        p,q=d.integers(1,4,size=(2,128))
        age=np.arange(1,12)[:,None]
        for code,initial,events in [('early',init,[(start+1,kind)]),('late',init,[(start+3,kind)]),
                                    ('multi',x,[(r,p),(h,q)])]:
            z=np.broadcast_to(initial,(11,128)).copy()
            y=z.copy()
            for onset,duration in events:
                persistent=(age>=onset)&(duration==3)
                y^=persistent
                z^=persistent|((duration<3)&(age>=onset)&(age<onset+duration))
            padded=np.pad(z,((2,0),(0,0)),mode='edge')
            target=np.median(np.lib.stride_tricks.sliding_window_view(padded,5,axis=0),axis=-1)
            assert np.array_equal(data[code][0],z[:9]) and np.array_equal(data[code][1],target)
            if code=='multi':
                assert np.array_equal(data['oracle'][0],z[:9]) and np.array_equal(data['oracle'][1],y[:9])
            else:
                assert np.array_equal(target,y[:9])


def table(mode):
    if mode=='multi':
        cases={spec:scenario(v,[(s,d),(s+g,e)],11) for spec in product(range(2),range(3,6),range(2,5),range(1,4),range(1,4))
               for v,s,g,d,e in [spec]}
    else:
        cases={(v,s,d):scenario(v,[(s+int(mode),d)],11) for v,s,d in product(range(2),range(4,8),range(4))}
    err=0
    dist=[Counter(),Counter()]
    for x,y in cases.values():
        for t in range(9):
            pred=sorted(x[max(0,j)] for j in range(t-2,t+3))[2]
            err+=int(pred!=y[t])
            for counter,end in zip(dist,[11,t+3]):
                counter[t,tuple(x[:end]),y[t]]+=1
    cost=[sum(min(c[i,x,0],c[i,x,1]) for i,x,v in c if v==0) for c in dist]
    return cases,dict(total=9*len(cases),wrong=err,full=cost[0],delay=cost[1])


def classify(key):
    seg=key.split('/')
    if len(seg)==1:
        return [int(key)]*36,[('steady',int(key))]*36
    if seg[0]=='multi':
        b,a,g,p,q=map(int,seg[1:])
        x,y=scenario(b,[(a,p),(a+g,q)],a+g+6)
        return x,[None]*(a-1)+[(f'multi/{a}/{g}',v) for v in y[a-1:]]
    if seg[0]=='long':
        b,a=map(int,seg[1:])
        return [b]*(a-1)+[1-b]*3+[b]*4,[None]*(a-1)+[('long',b)]*7
    b,a=map(int,seg[:2])
    x,y=scenario(b,[(a,3 if seg[2]=='change' else 2)],a+6)
    return x,[None]*(a-1)+[(str(a)+'/'+('amb' if i<2 else seg[2]),v) for i,v in enumerate(y[-7:])]


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    assert len(fit)==166 and set(rows['labels'])=={'0','2','multi'}
    for kind,results in rows['labels'].items():
        cases,expect=table(kind)
        assert {k:v for k,v in results.items() if k!='example'}==expect
        ex=results['example']
        if expect['full']:
            for y,name in enumerate(('zero','one')):
                obs,v=cases[tuple(ex[name])]
                assert obs==ex['obs'] and v[ex['step']-1]==y
        else:
            assert ex is None
    groups={}
    checks={'labels':True}
    for seed in ('282000','283000'):
        data=read(root/(seed+'.json.gz'))
        check_batches(int(seed))
        params,trace=fit_model(int(seed))
        assert data['trace']==trace
        old=read(ROOT.parent/'timing_1313/results'/(seed+'.json.gz'))['records']
        gaps={}
        for m,ref in [('late','2/latent'),('early','0/latent')]:
            gaps[m]=max(abs(x-y) for k,seq in old[ref].items() for x,y in zip(seq,data['records'][m][k],strict=True))
        assert gaps==rows['runs'][seed]['gaps']==data['gaps']
        checks[seed+'/same']=all(v<=1e-9 for v in gaps.values())
        for key,bits in fit.items():
            observed,labels=classify(key)
            assert observed==bits
            acts={'last':bits,'agree':[],'vote':[]}
            for i in range(len(bits)):
                w=[bits[max(0,i-j)] for j in range(3)]
                acts['agree'].append(w[0] if len(set(w))==1 else -1)
                acts['vote'].append(sorted(w)[1])
            for m,(w,v) in params.items():
                h=np.zeros(12)
                output=[]
                for i,b in enumerate(bits):
                    h=np.tanh(w[:12].T@h+w[-1]+w[-2]*(2*b-1))
                    prob=.5+.5*np.tanh((v[:-1]@h+v[-1])/2)
                    assert abs(prob-data['records'][m][key][i])<1e-9
                    output.append(1 if prob>=.8 else 0 if prob<=.2 else -1)
                acts[m]=output
                if key.startswith('long/'):
                    _,b,a=key.split('/')
                    ref=data['records'][m][b+'/'+a+'/change']
                    assert ref[:int(a)+2]==data['records'][m][key][:int(a)+2]
            assert acts==rows['runs'][seed]['actions'][key]
            for i,label in enumerate(labels):
                if label is None:
                    continue
                name,truth=label
                group=groups.setdefault(seed+'/'+name,{})
                for m,pred in acts.items():
                    z=group.setdefault(m,Counter(total=0,correct=0,defer=0,wrong=0,cost=0))
                    z['total']+=1
                    if pred[i]==truth:
                        z['correct']+=1
                    elif pred[i]<0:
                        z['defer']+=1
                        z['cost']+=1
                    else:
                        z['wrong']+=1
                        z['cost']+=4
    for key,panel in groups.items():
        z=panel['multi']
        if key.endswith('/steady'):
            checks[key]=z['correct']>=69 and z['wrong']==0
        elif '/multi/' in key:
            checks[key]=z['wrong']<=z['total']//100 and z['cost']<=panel['agree']['cost']
        elif not key.endswith('/long'):
            checks[key]=z['defer']==z['total'] if key.endswith('/amb') else z['correct']>=9
    assert doc==dict(groups=groups,checks=checks,labels=rows['labels'],keep=all(checks.values()))
    print('Verified observed-only targets, indistinguishable histories and paired recovery.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
