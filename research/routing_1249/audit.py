"""Independent schedule, personal route, prefix labels and paired error audit."""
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
    x,y=v['score'][2+slot]; avg=list(map(sum,zip(x,y))); a=avg.pop(receipt)
    return dict(state=v['state'],targets=targets,active=active,protected=ans[2:],
        layers=[max(range(4),key=s.__getitem__) for s in (x,y)],margin=(a-max(avg))/2)


def schedule():
    a=list(permutations(range(4),3)); forbidden=[{x,tuple((i+1)%4 for i in x)} for x in a]
    for seed in (123100,123400,124200,124500,124800):
        b=list(a);rng=random.Random(seed)
        while True:
            rng.shuffle(b)
            if all(v not in forbidden[i] for i,v in enumerate(b)):break
        for bag,v in zip(forbidden,b):bag.add(v)
    return [list(x+y) for x,y in zip(a,b)]


def audit(out,features=HERE.parent/'stream_1248/results'):
    rows=read(out/'decisions.json.gz');doc=read(out/'score.json');pairs=schedule();seen=set()
    total=defaultdict(lambda:defaultdict(Counter));methods=['original','clear','project']
    for seed in (282000,283000):
        for first in (34,35):
            group=f'{seed}-{first}';data={k:read(features/f'{seed}-c{first}-{k}.json.gz') for k in methods}
            for v in data.values():
                assert v['keyGap']<=1e-6 and v['reverseGap']<=1e-6
                assert v['questions'][:8]==[[18,24,34],[18,24,35],[17,24,34],[19,24,34],[16,24,34],[18,26,35],[18,25,35],[18,27,35]]
                assert [q[1]-24 for q in v['questions'][8:]]==list(range(4))*4
            for n,ys in enumerate(pairs):
                offset=n//8;seq=[[0,1,2,3,4,5],[0,3,4,1,5,2],[0,1,3,2,4,5]][offset]
                if first==35:seq=[(i+3)%6 for i in seq]
                bad=3*(n%2)+(n%6)//2;wrong=bad//3*3+(bad+(1 if offset!=1 else -1))%3
                bank=[None]*6
                for t,i in enumerate(seq+[bad],1):
                    label=ys[wrong] if t<7 and i==bad else ys[i];bank[i]=label
                    name=f'{group}-{n:02}-{t}';assert name not in seen;seen.add(name);r=rows[name]
                    assert bank==r['labels'] and i==r['slot']
                    table=[]
                    for side in (bank[:3],bank[3:]):
                        missing=set(range(4))-set(side)
                        cat='early' if None in side else 'complete' if len(missing)==1 else 'conflict'
                        table.append(dict(kind=cat,gold=min(missing) if cat=='complete' else None))
                    assert r['table']==table
                    assert set(r['arms'])=={k+x for k in methods for x in ('','_local')}
                    for parent,local in ((k,b) for k in methods for b in (False,True)):
                        method=parent+('_local' if local else '')
                        case=data[parent]['rows'][n];step=case['steps'][t-1]
                        assert (step['item'],step['receipt'])==(i,label)
                        previous=case['initial'] if t==1 else case['steps'][t-2]['read']['state']
                        assert step['prepared']!=step['read']['state']
                        if t==1 or parent=='original' and t<7:assert step['prepared']==previous
                        if t==7 or (t>1 and parent=='project'):
                            assert set(step['projection'])=={'m2.','m4.'}
                            for v in step['projection'].values():
                                assert v['den']>0 and v['after']<=max(1e-6,v['before']/10000)
                        else:assert step['projection'] is None
                        z=derive(step['read'],i,label,local);assert r['arms'][method]==z
                        errors=set();p=z['protected'];mask=z['active']; cnt=Counter(n=1,warn=int(len(set(z['layers']))==2))
                        cnt['prior']=5-bank.count(None);cnt['last']=int(p[i]!=label)
                        for j,y in enumerate(bank):
                            if y!=None and p[j]!=y:errors.add(('label',j));cnt['previous']+=j!=i
                        for j,(x,y) in enumerate(zip(p[6:],list(range(4))*4,strict=True)):
                            if x!=y:cnt['old']+=1;errors.add(('old',j))
                        for j,(x,y) in enumerate(zip(mask,[False]*2+[b!=None for b in bank]+[False]*16,strict=True)):
                            if x!=y:cnt['route']+=1;cnt['open' if x else 'miss']+=1;errors.add(('active',j))
                        for j,(goal,answer) in enumerate(zip(table,z['targets'],strict=True)):
                            cat=goal['kind'];cnt[cat]+=1
                            if goal['gold']!=answer['answer']:errors.add(('target',j));cnt[cat+'Err']+=1
                            if cat=='complete':
                                cnt['held']+=answer['answer']==None;cnt['rawErr']+=answer['raw']!=goal['gold']
                        if not local:baseline=errors
                        cnt.update(gained=len(baseline-errors),lost=len(errors-baseline),badSteps=int(bool(errors)))
                        for g in ('all',group,f'step{t}',f'order{offset}'):total[g][method].update(cnt)
    assert len(seen)==672 and seen==set(rows) and set(doc['cells'])==set(total)
    for g,v in total.items():
        assert set(doc['cells'][g])==set(v)=={k+x for k in methods for x in ('','_local')}
        for tag,c in v.items():
            assert c==Counter(doc['cells'][g][tag])
    flags={}
    for k in methods:
        a=total['all'][k];b=total['all'][k+'_local']
        flags[k]=dict(fixed=a['miss']+a['open']>0 and b['miss']+b['open']+b['previous']+b['last']==0,
                      intact=b['gained']>=1 and not b['lost'],clean=not b['badSteps'])
    assert flags==doc['checks'] and doc['passed']==all(v['fixed'] and v['intact'] for v in flags.values())
    print('Audited both gates on all 48384 saved question states')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
