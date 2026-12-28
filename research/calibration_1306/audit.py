"""Reconstruct calibration, interventions and metrics from source archives."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read,fit_model


def codes(w,k):
    return [sum(2**i for i in subset) for subset in combinations(range(w),k)]


def lookup(w,model):
    # Equal positions cancel. Each differing bit pair contributes two opposite messages.
    a,b,c=model
    delta=np.tanh(a[0]+a[3])+np.tanh(a[1]+a[2])-np.tanh(a[0]+a[2])-np.tanh(a[1]+a[3])
    dist=np.arange(4)
    x=dist[:,None]*delta
    logits=c[:-1]@np.tanh(b[:-1].T@x.T+b[-1,:,None])+c[-1]
    probs=1/(1+np.exp(-logits))
    out=[]
    for k in (2,3):
        arr=codes(w,k)
        counts=np.array([[(i^j).bit_count()//2 for j in arr] for i in arr])
        out.append(probs[counts])
    return out


def check_person(w,t,record,kernels):
    p=t['visible']
    a,b,c,d=t['change']
    assert sorted(p)==list(range(w)) and len({a,b,c,d})==4 and all(i in range(w) for i in (a,b,c,d))
    acts=t['questions']
    target=codes(w,3)
    src=codes(w,2)+target
    tab=dict(zip(t['codes'],t['values']))
    assert len(tab)==len(t['codes'])==len(t['values'])==len(src)-len(target)//4
    assert set(tab)<=set(src) and sorted(acts)==sorted(codes(w,2)) and all(tab[x] in (0,1) for x in acts)
    assert all(list(tab.values()).count(v)==(len(tab)-len(acts))//6 for v in (-1,-2))
    expected=[]
    nn={}
    for kernel,block in zip(kernels,(codes(w,2),target)):
        labels=np.array([tab.get(x,-3) for x in block])
        val=np.stack([kernel[:,labels==y].sum(1) for y in (0,1)],1)
        expected.extend(val.tolist())
        for code,(u,v) in zip(block,val):
            nn[code]=0 if .9<=u<=1.1 and v<=.1 else 1 if .9<=v<=1.1 and u<=.1 else -4
    assert np.allclose(expected,record['mass'],atol=1e-10,rtol=0)
    def remap(x,change):
        for i,j in change:
            if (x>>i^x>>j)&1:
                x^=(1<<i)|(1<<j)
        return sum(1<<p[i] for i in range(w) if x&(1<<i))
    hs=[[]]+[[pair] for pair in combinations(range(w),2)]
    q=np.array([[remap(x,h) for x in acts] for h in hs])
    hold=np.array([[remap(x,h) for x in target] for h in hs])
    tables={}
    for mode,codebook in [('table',tab),('neural',nn)]:
        vec=np.array([max(-4,codebook.get(i,-4)) for i in range(1<<w)])
        tables[mode]=(vec[q],vec[hold])
    worlds={'clean':[],'swap':[(a,b)],'flip':[(a,b)],'double':[(a,b),(c,d)]}
    gold={k:[tab.get(remap(x,v),-3) for x in target] for k,v in worlds.items()}
    return worlds,gold,tables,[[tab[remap(x,v)] for x in acts] for v in worlds.values()]


def replay(method,k,answers,bank):
    pred,test=bank
    live=list(range(len(pred))) if method!='trust' else [0]
    log=[]
    for turn in range(8):
        if method in ('silent','trust') or len(live)<2:
            break
        if method=='random':
            addr=turn
        else:
            opts=[]
            for i,vals in enumerate(pred[live].T.tolist()):
                opts.append((min(vals.count(0),vals.count(1)),-i))
            priority,neg=max(opts)
            if priority==0:
                break
            addr=-neg
        y=answers[addr]
        if k=='flip' and not log:
            y=1-y
        live=[ix for ix in live if pred[ix,addr]==y]
        log.append([addr,y,len(live)])
    now=[]
    for col in test[live].T.tolist():
        pool=set(col)
        now.append(min(pool) if len(pool)==1 and min(pool)>=0 else -4)
    return dict(log=log,live=live,now=now)


def tally(records):
    counts=Counter()
    for goal,state in records:
        counts['asks']+=len(state['log'])
        counts['maxAsk']=max(counts['maxAsk'],len(state['log']))
        n=len(state['live'])
        counts['empty']+=int(n==0)
        counts['many']+=int(n>1)
        counts['stalled']+=int(n>1 and len(state['log'])<8)
        for y,x in zip(goal,state['now'],strict=True):
            counts['total']+=1
            counts['valid']+=int(y in (0,1))
            if x==-4:
                counts['defer']+=1
            elif x==y:
                counts['correct']+=1
            else:
                counts['wrong']+=1
                counts[{-1:'missing',-2:'conflict',-3:'new'}.get(y,'old')]+=1
    return {s:counts[s] for s in 'asks maxAsk empty many stalled total valid defer correct wrong new missing conflict old'.split()}


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    stats=read(root/'score.json')
    assert set(fit)=={'8','12'} and len(rows)==64
    groups={}
    checks={}
    methods=['trust','silent','random','active','table']
    for seed in ['282000','283000']:
        data=read(root/(seed+'.json.gz'))
        params,trace=fit_model(int(seed))
        assert trace==data['trace'] and set(data['rows'])==set(fit)
        for width,seq in fit.items():
            assert len(seq)==len(data['rows'][width])==16
            name=seed+'/'+width
            w=int(width)
            kernels=lookup(w,params['relative'])
            opp=changed=shared=wrong=diff=0
            agg={(k,m):[] for k in ('clean','swap','flip','double') for m in methods}
            for j,t in enumerate(seq):
                r=data['rows'][width][j]
                worlds,gold,tables,answers=check_person(w,t,r,kernels)
                first,other=('clean','swap') if j%2==0 else ('swap','clean')
                expect={}
                for m in methods:
                    bank=tables['table' if m=='table' else 'neural']
                    sessions={k:replay(m,k,y,bank) for k,y in zip(worlds,answers)}
                    sessions[first]['later']=sessions[first]['now'].copy()
                    sessions[first]['shared']=sessions[other]['now'].copy()
                    expect[m]=sessions
                    for k in worlds:
                        agg[k,m].append((gold[k],sessions[k]))
                assert r['events']==expect and rows[name+'/'+str(j)]==dict(gold=gold,events=expect)
                opp+=sum({x,y}=={0,1} for x,y in zip(gold[first],gold[other]))
                diff+=sum(expect['table'][k]!=expect['active'][k] for k in worlds)
                z=expect['active'][first]
                for y,x,u,v in zip(gold[first],z['now'],z['later'],z['shared']):
                    changed+=int(x!=u)
                    shared+=int(x!=v)
                    wrong+=int(v!=-4 and v!=y)
            variants={k:{m:tally(agg[k,m]) for m in methods} for k in worlds}
            groups[name]=dict(opposite=opp,changed=changed,shared=shared,wrong=wrong,diff=diff,variants=variants)
            gain=Counter()
            for k in ('clean','swap'):
                z=variants[k]['active']
                checks[name+'/'+k]=z['maxAsk']<9 and z['wrong']==0 and z['correct']*100>=90*z['valid']
                for m in methods:
                    gain[m]+=variants[k][m]['correct']
            checks[name+'/gain']=gain['active']>gain['silent'] and gain['active']>gain['random']
            checks[name+'/recall']=not changed
    assert stats==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Replayed every query, candidate set and readout.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
