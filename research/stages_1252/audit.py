"""Verify T1252 from T1250 raw records, the curriculum and new intermediate readings."""
from itertools import permutations
import random
from pathlib import Path
from collections import Counter, defaultdict
import json, gzip, sys
HERE=Path(__file__).resolve().parent


def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def derive(v,slot,receipt,local):
    active=[]; ans=[]
    for i in range(24):
        scope=sum(v['fraction'][i])/2>.125
        assert scope==bool(v['scope'][i])
        active.append((scope or local) and sum(v['coverage'][i])/2>.99)
        if active[i]:
            x,y=v['score'][i]; f=lambda j:x[j]+y[j]
        elif scope and sum(v['value'][i]):f=lambda j:-v['value'][i][j]
        else:f=lambda j:v['before'][i][j]
        ans.append(max(range(4),key=f))
    targets=[]
    for i in (0,1):
        start=2+3*i; x,y,z=ans[start:start+3]
        ready=bool(v['scope'][i]) and not active[i] and active[start:start+3]==[True]*3
        diff=x!=y and y!=z and x!=z
        targets.append(dict(raw=ans[i],covered=ready,distinct=diff,answer=ans[i] if ready and diff else None))
    layers=[];margins=[]
    for i,y in enumerate(receipt,2):
        x1,x2=v['score'][i];layers.append([max(range(4),key=q.__getitem__) for q in (x1,x2)])
        def gap(q):return min(q[y]-q[j] for j in range(4) if y!=j)
        margins.append([gap(x1),gap(x2),gap(list(map(sum,zip(x1,x2))))/2])
    return dict(state=v['state'],targets=targets,active=active,protected=ans[2:],
        layers=layers,margins=margins)


def schedule():
    a=list(permutations(range(4),3)); forbidden=[{x,tuple((i+1)%4 for i in x)} for x in a]
    for seed in (123100,123400,124200,124500,124800,125000):
        b=list(a);rng=random.Random(seed)
        while True:
            rng.shuffle(b)
            if all(v not in forbidden[i] for i,v in enumerate(b)):break
        for bag,v in zip(forbidden,b):bag.add(v)
    return [list(x+y) for x,y in zip(a,b)]


def audit(out,features=HERE/'results'):
    rows=read(out/'decisions.json.gz');doc=read(out/'score.json');pairs=schedule();seen=set()
    counts=defaultdict(lambda:defaultdict(Counter))
    for seed in (282000,283000):
        for cue in (34,35):
            group=f'{seed}-{cue}'
            for mode in ('original','clear'):
                key=f'{seed}-c{cue}-{mode}.json.gz'
                base=read(HERE.parent/'successive_1250/results'/key);data=read(features/key)
                assert data['keyGap']<=1e-6 and data['reverseGap']<=1e-6
                assert data['seed']==seed and data['first']==cue and data['mode']==mode
                assert len(data['rows'])==24
                for n,ys in enumerate(pairs):
                    a=base['rows'][n]['steps'];b=data['rows'][n]['steps'];bank={}
                    bad=[5,2,3,0,4,1][n%6];other=3*(1-bad//3)+(bad+1)%3
                    for j in range(6):bank[a[j]['item']]=a[j]['receipt']
                    assert set(bank)==set(range(6))
                    assert all(bank[i]==ys[i] for i in bank if i!=bad)
                    for t,i in enumerate([bad,other,3*(bad//3)+(bad-1)%3],7):
                        name=f'{group}-{n:02}-{t}-{mode}';assert name not in seen;seen.add(name)
                        side=i//3;start=3*side
                        y=ys[i] if t==7 else next(j for j in range(4) if j not in [bank[m] for m in range(start,start+3)])
                        before=bank[i];assert before!=y;bank[i]=y
                        labels=[bank[j] for j in range(6)];gold=[]
                        for j in (0,3):
                            answer,=set(range(4))-set(labels[j:j+3]);gold.append(answer)
                        step=b[t-1];assert step['item']==i and step['receipt']==y
                        assert step['end']==a[t-1]['read']['state'] and step['removed']['state']==a[t-1]['prepared']
                        assert b[t-2]['end']==a[t-2]['read']['state']
                        for z in step['projection'].values():assert z['den']>0 and z['after']<=max(1e-6,z['before']/10000)
                        raw=dict(A=a[t-2]['read'],B=step['removed'],C=step['direct'],D=a[t-1]['read'])
                        v={k:derive(r,i,labels,True) for k,r in raw.items()}
                        assert rows[name]==dict(slot=i,gold=gold,labels=labels,views=v)
                        axes=[counts[g][mode] for g in ('all',str(seed),group,'step'+str(t))]
                        for c in axes:c.update(n=1)
                        wrong={k:{j for j in range(6) if s['protected'][j]!=labels[j]} for k,s in v.items()}
                        prior=set(range(6))-{i};valid=prior-wrong['A'];loss=valid&wrong['D'];direct=valid&wrong['C']
                        for j in prior:
                            x=Counter(prior=1)
                            if j in loss:
                                x['new']+=1;x['erase' if j in wrong['B'] else 'write']+=1
                                x['both' if j in direct else 'onlyD']+=1
                                for col,site in enumerate(('L2','L4')):
                                    for u,w,tag in [('A','B','erase'),('B','D','write')]:
                                        if v[u]['margins'][j][col]>v[w]['margins'][j][col]:x[site+tag]+=1
                            if j in direct:x['directNew']+=1
                            if j in valid and j in wrong['B'] and j not in loss:x['transient']+=1
                            for c in axes+[counts['same' if j//3==side else 'other'][mode]]:c.update(x)
                        x=Counter()
                        for k in 'CD':
                            s=v[k];x[k+'newErr']+=i in wrong[k]
                            x[k+'route']+=sum(m!=p for m,p in zip(s['active'],[False]*2+[True]*6+[False]*16,strict=True))
                            x[k+'old']+=sum(m!=p for m,p in zip(s['protected'][6:],list(range(4))*4,strict=True))
                            for j,q in enumerate(s['targets']):
                                if q['answer']!=gold[j]:x[k+('other' if j!=side else 'changed')]+=1
                                if q['raw']!=gold[j]:
                                    x[k+'raw']+=1
                                    if k=='D' and not any(m//3==j for m in wrong[k]):x['Dclean']+=1
                        r=1-side
                        if v['A']['targets'][r]['raw']==gold[r]!=v['D']['targets'][r]['raw']:
                            x['otherRankNew']+=1;x['otherRankWrite' if v['B']['targets'][r]['raw']==gold[r] else 'otherRankErase']+=1
                        for c in axes:c.update(x)
    assert seen==set(rows) and len(seen)==576 and set(counts)==set(doc['cells'])
    for g,modes in counts.items():
        assert set(modes)==set(doc['cells'][g])
        for k,c in modes.items():assert Counter(doc['cells'][g][k])==c
    z=counts['all']['clear'];assert z['erase']+z['write']==z['new']==11
    assert doc['priority']==('both' if max(z['erase'],z['write'])<8 else max(['erase','write'],key=z.__getitem__))
    print('Checked 576 matched revisions, 2880 unchanged receipts and four states per revision')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results',Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results')
