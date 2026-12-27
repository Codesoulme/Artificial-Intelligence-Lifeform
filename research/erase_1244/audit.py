"""Independently reconstruct the scheduled worlds and all decisions from T1244 and T1242 traces."""
from pathlib import Path
from itertools import permutations
from collections import defaultdict, Counter
import sys, random, gzip, json
HERE=Path(__file__).resolve().parent


def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def schedule():
    a=list(permutations(range(4),3)); forbidden=[{x,tuple((i+1)%4 for i in x)} for x in a]
    for seed in (123100,123400,124200):
        b=list(a);rng=random.Random(seed)
        while True:
            rng.shuffle(b)
            if all(v not in forbidden[i] for i,v in enumerate(b)):break
        for bag,v in zip(forbidden,b):bag.add(v)
    return [list(x+y) for x,y in zip(a,b)]


def audit(out,features=HERE/'results'):
    rows=read(out/'decisions.json.gz');doc=read(out/'score.json');pairs=schedule()
    assert len(rows)==96
    totals=defaultdict(Counter); checks={}; ids={}
    for seed in (282000,283000):
        for first in (34,35):
            tag=f'{seed}-{first}';batch=read(features/f'{seed}-c{first}.json.gz')
            ref=read(HERE.parent/f'amend_1242/results/{seed}-c{first}.json.gz')
            assert ids.setdefault(seed,batch['identity'])==batch['identity']
            assert batch['keyGap']<=1e-6 and batch['reverseGap']<=1e-6
            assert batch['questions'][:8]==[[16,27,34],[16,27,35],[18,27,34],[17,27,34],[19,27,34],[16,25,35],[16,24,35],[16,26,35]]
            assert [q[1]-24 for q in batch['questions'][8:]]==list(range(4))*4
            for n,w in enumerate(pairs):
                a=rows[f'{tag}-{n:02}'];r=batch['rows'][n]; j=n%2; p=(n%6)//2; k=j*3+p
                initial=w.copy(); initial[k]=w[j*3+(p+1)%3]
                order=[i for pair in zip(range(3),range(3,6)) for i in (pair if first==34 else pair[::-1])]
                seq=r['steps'];assert [s['item'] for s in seq]==order+[k]
                assert [s['receipt'] for s in seq]==[initial[i] for i in order]+[w[k]]
                assert len({r['initial'],*(s['updated'] for s in seq)})==8
                assert a['old']==initial and a['new']==w and a['slot']==k
                gold=[next(x for x in range(4) if x not in tri) for tri in (w[:3],w[3:])]
                assert a['table']==gold
                count=Counter(n=1)
                src=ref['rows'][n]
                assert r['before']==src['before'] and r['steps'][:6]==src['steps'][:6]
                assert src['steps'][-1]['pre']==seq[-1]['pre'] and r['nativePre']==src['steps'][-1]['native']
                assert set(r['erase'])=={'m2.','m4.'}
                assert all(0<=s['after']<=s['before']*1e-4 and min(s['before'],s['den'],s['change'])>0 for s in r['erase'].values())
                assert a['error']==max(s['after']/s['before'] for s in r['erase'].values())
                for t,step in [('before',5),('after',6),('baseline',6)]:
                    v=src['after'] if t=='baseline' else r[t]; report=a[t]
                    seq=src['steps'] if t=='baseline' else r['steps']
                    assert report['state']==v['state']==seq[step]['updated']
                    pred=[]; on=[]
                    for i in range(24):
                        scope=sum(v['fraction'][i])/2>.125
                        assert scope==bool(v['scope'][i])
                        on.append(scope and sum(v['coverage'][i])>1.98)
                        if on[i]:
                            m,b=v['score'][i]; y=max(range(4),key=lambda x:m[x]+b[x])
                        elif scope and sum(v['value'][i]): y=min(range(4),key=v['value'][i].__getitem__)
                        else: y=max(range(4),key=v['before'][i].__getitem__)
                        pred.append(y)
                    assert report['protected']==pred[2:] and report['active']==on
                    ans=[]
                    for side in (0,1):
                        idx=2+side*3; raw=pred[side]
                        ready=bool(v['scope'][side]) and not on[side] and on[idx:idx+3]==[True]*3
                        x,y,z=pred[idx:idx+3]; different=x!=y and y!=z and x!=z
                        ans.append(raw if ready and different else None)
                        assert report['targets'][side]==dict(raw=raw,covered=ready,distinct=different,answer=ans[-1])
                        if side==j:
                            count[t+'Lack']=int(not ready); count[t+'CoverageRight']=int(ready and raw==gold[j])
                    count[t+'Other']=int(ans[1-j]==gold[1-j]);count[t+'Read']=int(pred[2+k]==w[k])
                    count[t+'Stale']=int(pred[2+k]==initial[k]);count[t+'Right']=int(ans[j]==gold[j])
                    count[t+'Raw']=int(pred[j]==gold[j]);count[t+'Held']=int(ans[j] is None)
                    count[t+'Wrong']=int(ans[j] not in (None,gold[j]))
                    count[t+'OldErrors']=sum(x!=y for x,y in zip(pred[8:],list(range(4))*4,strict=True))
                    count[t+'Misroute']=sum(x!=y for x,y in zip(on,[False]*2+[True]*6+[False]*16,strict=True))
                    count[t+'Damage']=sum(x!=y for i,(x,y) in enumerate(zip(pred[2:8],w)) if i!=k)
                for f,up,down in [('Right','recovered','lost'),('Raw','rawGain','rawLoss')]:
                    diff=count['after'+f]-count['baseline'+f]
                    count[up]=max(0,diff); count[down]=max(0,-diff)
                for key in ('all',tag,f'pos{p+1}',f'side{34+j}'):totals[key].update(count)
            z=totals[tag]
            checks[tag]=dict(improve=z['recovered']-z['lost']>=8,before=z['beforeOther']+z['beforeHeld']+z['beforeStale']==72,
                new=z['afterRead']>21,transfer=z['afterRight']>21,gain=z['afterRight']>=18+z['beforeRight'],
                protect=z['afterOther']==24 and sum(v for k,v in z.items() if not k.startswith('baseline') and k.endswith(('Damage','Misroute','OldErrors')))==0)
    assert doc['cells']=={k:dict(v) for k,v in totals.items()} and doc['checks']==checks
    assert doc['passed']==all(all(v.values()) for v in checks.values())
    print('Verified 672 events, 6912 paired question reads and every amendment comparison')


if __name__=='__main__':
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results',Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results')
