"""Reconstruct text, candidate partitions, adaptive teaching and every read."""
from itertools import product
from pathlib import Path
import sys
import numpy as np
from train import ROOT,read


def inputs(seed):
    source=read(ROOT.parent/'attention_1279/results/fit.json')['extended/normal']
    rng=np.random.default_rng(seed)
    def item(a,w):
        phrase=['上回查实的方位','现在推断的方向'][a]
        scores=np.array(source['models']['gate']['w'])
        pred=scores[-1].copy()
        for ch in phrase:
            if ch in source['alphabet']:
                pred+=scores[source['alphabet'].index(ch)]
        assert pred.argmax()==a
        return dict(text='从'+phrase+'出发，依次执行'+'、'.join(w)+'。',start=a,
                    ops=[dict(青=0,白=1,赤=2)[c] for c in w])
    pool=[item(a,w) for n in [2,3] for a in (0,1) for w in product('青白赤',repeat=n)]
    rng.shuffle(pool)
    people=rng.choice(64,8,replace=False).tolist()
    test=[]
    for n in range(4,12):
        a=int(rng.integers(2))
        while True:
            w=['青白赤'[i] for i in rng.integers(3,size=n)]
            if w!=w[::-1]:
                break
        test+=[item(a,w),item(a,w[::-1])]
    return dict(pool=pool,test=test,people=people,random=[rng.choice(72,6,replace=False).tolist() for _ in range(32)])


def answer(x,p):
    rules=dict(zip('青白赤',[(p//d%2,p//(d*2)%2) for d in [1,4,16]]))
    region,words=x['text'][:-1].split('出发，依次执行')
    target=['从上回查实的方位','从现在推断的方向'].index(region)
    for name in words.split('、'):
        target=rules[name][target]
    return target


def verify(cfg,data,turn,rows):
    allp=set(range(64))
    def cases(x):
        ones={p for p in allp if answer(x,p)}
        return allp-ones,ones
    pool=list(map(cases,cfg['pool']))
    tests=list(map(cases,cfg['test']))
    def choose(ids,bits):
        rem=allp.intersection(*(pool[q][v] if v in (0,1) else set() for q,v in zip(ids,bits,strict=True)))
        return max((q for q in range(72) if q not in ids),key=lambda q:min(len(rem&s) for s in pool[q]))
    def classify(ids,bits):
        rem=allp.copy()
        for q,v in zip(ids,bits,strict=True):
            rem&=pool[q][v] if v in (0,1) else set()
        return [0 if rem and rem<=zero else 1 if rem and rem<=one else None for zero,one in tests]
    def dest(v):
        return None if v is None else 6+(v if not turn else 1-v)
    sums={m:[0,0] for m in ('active','fixed','random','single')}
    assert len(rows['pop'])==64 and len(rows['pupils'])==8
    for p,r in enumerate(rows['pop']):
        ids=[]
        def labels(ix):
            return [int(p in pool[q][1]) for q in ix]
        for _ in range(6):
            ids.append(choose(ids,labels(ids)))
        truth=[answer(x,p) for x in cfg['test']]
        def totals(out,name):
            got=sum(v==w for v,w in zip(out,truth))
            bad=16-got-out.count(None)
            sums[name][0]+=got
            sums[name][1]+=bad
            return [got,bad]
        def rec(ix,name):
            return totals(classify(ix,labels(ix)),name)
        singles=[answer(dict(text='从'+role+'出发，依次执行'+c+'。'),p)
                 for c in '青白赤' for role in ('上回查实的方位','现在推断的方向')]
        single=[]
        for x in cfg['test']:
            v=x['start']
            for symbol in x['ops']:
                v=singles[symbol*2+v]
            single.append(v)
        assert r==dict(ids=ids,active=rec(ids,'active'),fixed=rec(range(6),'fixed'),
                       random=[rec(ix,'random') for ix in cfg['random']],single=totals(single,'single'))
    faults=diff=damage=pairs=both=0
    metrics={m:[0,0,0] for m in ('live','table','shift','frozen')}
    steps=data['steps']
    assert len(steps)==24 and data['bytes']==131072 and data['weights']
    for j,p in enumerate(cfg['people']):
        pupil=rows['pupils'][j]
        assert pupil['person']==p and len(pupil['events'])==24
        ids=[]
        actual=[]
        prev=[]
        ideal=[0,1]
        for i,e in enumerate(pupil['events']):
            step=steps[i]
            cmp=None
            if i:
                assert steps[i-1]['after'][j]==step['before'][j]
            if i<6:
                k=i
                q=choose(ids,prev)
                assert q==step['questions'][j]
                ids.append(q)
                v=answer(cfg['pool'][q],p)
            elif i<8:
                k=i
                v=i-6
            else:
                z=i-8
                v=(z+turn+2)%4
                slot=dest(answer(cfg['test'][z],p))
                ideal[slot-6]=v
                choices={m:dest(classify(*args)[z]) for m,args in {
                    'live':(ids,prev[:6]),'table':(ids,actual[:6]),
                    'shift':(ids,prev[1:6]+prev[:1]),'frozen':([],[])}.items()}
                k=choices['live']
                diff+=int(k!=choices['table'])
                for m,c in choices.items():
                    metrics[m][2 if c is None else 0 if c==slot else 1]+=1
                if i%2==0:
                    want0,correct0=slot,slot==k
                elif slot!=want0:
                    pairs+=1
                    both+=int(correct0 and slot==k)
                cmp=dict(choices=choices,want=slot,goal=ideal)
            assert (step['destinations'][j],step['values'][j])==(k,v)
            changed=step['before'][j]!=step['after'][j]
            stats=step['stats'][j]
            if k is None:
                assert stats is None and not changed
            else:
                assert set(stats)=={'m2.','m4.'}
                if i<8:
                    actual.append(v)
                else:
                    actual[k]=v
            n=len(actual)
            a=step['reads'][j]
            pred=[max(range(4),key=lambda m:u[m]+w[m]) for u,w in a['score'][:n]]
            low=sum(np.mean(c)<=.99 for c in a['coverage'][:n])
            inv=sum(c['rank']!=n or c['current']>1e-6 or c['spill']>1e-6 for c in (stats or {}).values())
            rev=pred!=a['reverse'][:n] or a['scoreGap']>1e-6 or a['coverGap']>1e-6
            spill=sum(x!=pred[m] and m!=k for m,x in enumerate(prev))
            assert e==dict(k=k,value=v,read=pred,sim=actual,compare=cmp,low=low,invalid=inv,
                           reverse=rev,spill=spill,changed=changed)
            faults+=low+inv+int(rev)+spill+int(actual!=pred)
            if i>=8:
                damage+=sum(a!=b for a,b in zip(pred[6:],ideal))
            prev=pred
        assert pupil['ids']==ids
        faults+=int(ids!=rows['pop'][p]['ids'])
    return dict(sums=sums,metrics=metrics,faults=faults,diff=diff,damage=damage,pairs=pairs,both=both)


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    slots=[[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35]],
           [[19,24,34],[19,24,35],[16,24,34],[18,24,34],[17,24,34],[19,26,35],[19,25,35],[19,27,35]]]
    groups={}
    checks={}
    for turn,key in enumerate(('282000','283000')):
        data=read(root/(key+'.json.gz'))
        assert data['items']==slots[turn][::1-2*turn] and data['seed']==int(key)
        assert fit[key]==inputs(3761520+turn*1000000)
        g=verify(fit[key],data,turn,rows[key])
        groups[key]=g
        s=g['sums']
        m=g['metrics']
        n,bad=s['active']
        checks[key+'/pop']=n/1024>=.9 and not bad and n>max(s['fixed'][0],s['random'][0]/32)
        checks[key+'/single']=s['single']==[1024,0]
        u,w,_=m['live']
        checks[key+'/live']=u>=116 and not w and all(u>m[t][0] for t in ('frozen','shift'))
        checks[key+'/storage']=not (g['faults'] or g['diff'])
    assert set(fit)==set(rows)==set(groups)
    assert doc==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified text, teaching policies, readout interventions, and live states.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
