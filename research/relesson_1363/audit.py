"""Reconstruct text, candidate partitions, adaptive teaching and every read."""
from collections import Counter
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
    tests=[item(int(rng.integers(2)),['青白赤'[j] for j in rng.integers(3,size=n)]) for n in range(12,28)]
    partitions=[{p for p in range(64) if answer(q,p)} for q in pool]
    lessons=[]
    for p in people:
        rem=set(range(64))
        ids=[]
        values=[]
        for _ in range(6):
            def gain(q):
                return min(len(rem&partitions[q]),len(rem-partitions[q]))
            j=max((q for q in range(72) if q not in ids),key=gain)
            if not gain(j):
                break
            ids.append(j)
            values.append(int(p in partitions[j]))
            rem=rem&partitions[j] if values[-1] else rem-partitions[j]
        lessons.append(dict(ids=ids,values=values+[2]*(6-len(ids)),target=len(ids)-1))
    return dict(bank=pool,people=people,lessons=lessons,tests=tests)


def answer(x,p):
    rules=dict(zip('青白赤',[(p//d%2,p//(d*2)%2) for d in [1,4,16]]))
    region,words=x['text'][:-1].split('出发，依次执行')
    target=['从上回查实的方位','从现在推断的方向'].index(region)
    for name in words.split('、'):
        target=rules[name][target]
    return target


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    slots=[[[18,26,34],[18,26,35],[19,26,34],[17,26,34],[16,26,34],[18,24,35],[18,27,35],[18,25,35]],
           [[19,24,34],[19,24,35],[16,24,34],[18,24,34],[17,24,34],[19,26,35],[19,25,35],[19,27,35]]]
    groups={}
    checks={}
    for turn,key in enumerate(('282000','283000')):
        data=read(root/(key+'.json.gz'))
        assert data['items']==slots[turn][::1-2*turn] and data['seed']==int(key)
        cfg=inputs(3761630+turn*1000000)
        assert cfg==fit[key] and len(data['steps'])==10 and len(rows[key])==8
        g=Counter()
        for j,lesson in enumerate(cfg['lessons']):
            bank=[cfg['bank'][k] for k in lesson['ids']]
            def solve(v):
                rem={p for p in range(64) if all(x==2 or answer(q,p)==x for q,x in zip(bank,v))}
                out=[]
                for q in cfg['tests']:
                    values={answer(q,p) for p in rem}
                    out.append(values.pop() if len(values)==1 else None)
                return out
            events=rows[key][j]
            v=lesson['values'].copy()
            k=lesson['target']
            patch=[1-v[k],2,1-v[k],v[k]]
            old=[]
            for i,(step,e) in enumerate(zip(data['steps'],events,strict=True)):
                if i>=6:
                    v[k]=patch[i-6]
                loc=i if i<6 else k
                n=min(i+1,6)
                assert (step['destinations'][j],step['values'][j])==(loc,v[loc])
                if i:
                    assert step['before'][j]==events[i-1]['stamp']
                assert step['after'][j]!=step['before'][j]
                stats=step['stats'][j]
                assert set(stats)=={'m2.','m4.'}
                a=step['reads'][j]
                pred=[max(range(4),key=lambda x:u[x]+w[x]) for u,w in a['score'][:n]]
                assert len(pred)==n
                low=sum(np.mean(c)<=.99 for c in a['coverage'][:n])
                inv=sum(c['rank']!=n or c['current']>1e-6 or c['spill']>1e-6 for c in stats.values())
                rev=pred!=a['reverse'][:n] or a['scoreGap']>1e-6 or a['coverGap']>1e-6
                spill=sum(x!=pred[m] and m!=loc for m,x in enumerate(old))
                g.update(dict(slots=n,errors=sum(x!=y for x,y in zip(pred,v)),invalid=inv,low=int(low),
                              reverse=int(rev),spill=spill))
                panel={}
                if i>=5:
                    if i==5:
                        initial=solve(pred)
                        last=initial
                    panel=dict(table=solve(v),live=solve(pred),frozen=initial,delay=last)
                    last=panel['live']
                    for name,ans in panel.items():
                        g[name]+=16-sum(x!=y for x,y in zip(ans,panel['table']))
                assert e==dict(live=pred,table=v[:n],panel=panel,stamp=step['after'][j],
                               low=low,invalid=inv,reverse=rev,spill=spill)
                old=pred
            g['sameStamp']+=int(events[-1]['stamp']==events[5]['stamp'])
            start,edit,drop,again,end=[z['panel']['live'] for z in events[5:]]
            g['restored']+=int(start==end and edit==again)
            for h,col in enumerate(zip(*(z['panel']['table'] for z in events[5:]))):
                x,y,z,w,b=col
                assert (x,y)==(b,w)
                g['flips']+=int({x,y}=={0,1})
                g['withdraw']+=int(y is not None and z is None)
                g['relearn']+=int(z is None and w is not None)
                g['unsupported']+=int(z is None and drop[h] is not None)
        groups[key]=dict(g)
        checks[key+'/state']=sum(g[x] for x in ('errors','spill','low','invalid','reverse'))==0
        checks[key+'/match']=g['live']==640 and g['unsupported']==0 and g['restored']==8 and g['table']==640
        checks[key+'/change']=all(g[x]>=16 for x in ('flips','withdraw','relearn'))
        checks[key+'/controls']=g['live']>g['delay'] and g['live']>g['frozen']
    assert set(fit)==set(groups)==set(rows)
    assert read(root/'score.json')==dict(groups=groups,checks=checks,keep=all(checks.values()))
    print('Verified corrections, withdrawals and long requests.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
