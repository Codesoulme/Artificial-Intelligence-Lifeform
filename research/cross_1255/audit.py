"""Independent reconstruction of both curricula and both input layouts."""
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


def schedule(last):
    a=list(permutations(range(4),3)); forbidden=[{x,tuple((i+1)%4 for i in x)} for x in a]
    for seed in (123100,123400,124200,124500,124800,125000,125400):
        b=list(a);rng=random.Random(seed)
        while True:
            rng.shuffle(b)
            if all(v not in forbidden[i] for i,v in enumerate(b)):break
        for bag,v in zip(forbidden,b):bag.add(v)
        if seed==last:return [list(x+y) for x,y in zip(a,b)]
    raise ValueError(last)


def audit(out,features=HERE/'results'):
    rows=read(out/'decisions.json.gz');doc=read(out/'score.json');seen=set()
    total=defaultdict(lambda:defaultdict(Counter))
    tags={'aa','ab','ba','bb'}
    failed={tag:set() for tag in tags};damage={tag:set() for tag in tags}
    for stream in ('a','b'):
        original=stream=='a'
        archive=HERE.parent/('successive_1250' if original else 'shift_1254')/'results'
        pairs=schedule(125000 if original else 125400)
        methods=[stream*2,'ab' if original else 'ba']
        for seed,first in [(s,f) for s in (282000,283000) for f in (34,35)]:
            group=f'{seed}-{first}'
            data={methods[0]:read(archive/f'{seed}-c{first}-clear.json.gz'),
                  methods[1]:read(features/f'{seed}-c{first}-{methods[1]}.json.gz')}
            for k,v in data.items():
                assert (v['mode'],v['first'],v['seed'])==('clear' if k==methods[0] else k,first,seed)
                assert v.get('historyBytes',0)==0 and len(v['rows'])==24
                assert v['keyGap']<=1e-6 and v['reverseGap']<=1e-6
                if k[1]=='a':
                    items=[[19,25,34],[19,25,35],[18,25,34],[16,25,34],[17,25,34],[19,27,35],[19,24,35],[19,26,35]]
                else:
                    items=[[16,26,34],[16,26,35],[19,26,34],[17,26,34],[18,26,34],[16,24,35],[16,27,35],[16,25,35]]
                assert v['questions']==items+[[x,y,32] for x in range(16,20) for y in range(24,28)]
            for n,ys in enumerate(pairs):
                offset=n//8
                if original:
                    seq=[[0,1,2,3,4,5],[0,3,1,4,2,5],[0,1,3,4,2,5]][offset]
                    bad=[5,2,3,0,4,1][n%6];direction=1
                else:
                    seq=[[0,1,2,3,4,5],[0,3,4,1,2,5],[0,3,1,2,4,5]][offset]
                    bad=[1,4,2,5,0,3][n%6];direction=-1
                if first==35:seq=[(i+3)%6 for i in seq]
                wrong=bad//3*3+(bad+direction*(1 if offset!=1 else -1))%3
                bank=[None]*6;previousPred={}
                revisions=[bad,3*(1-bad//3)+(bad+direction)%3,3*(bad//3)+(bad-direction)%3]
                for t,i in enumerate(seq+revisions,1):
                    label=ys[wrong] if t<7 and i==bad else ys[i]
                    if t>7:
                        start=3*(i//3);label=6-sum(bank[start:start+3])
                    if t>=7:assert bank[i]!=label
                    bank[i]=label
                    name=f'{stream}-{group}-{n:02}-{t}';assert name not in seen;seen.add(name);r=rows[name]
                    assert bank==r['labels'] and i==r['slot']
                    table=[]
                    for side in (bank[:3],bank[3:]):
                        missing=set(range(4))-set(side)
                        cat='early' if None in side else 'complete' if len(missing)==1 else 'conflict'
                        table.append(dict(kind=cat,gold=min(missing) if cat=='complete' else None))
                    assert r['table']==table and r['priorChanges']==revisions[:max(0,t-7)]
                    assert set(r['arms'])==set(methods)
                    ref=data[methods[0]]['rows'][n]
                    for method in methods:
                        case=data[method]['rows'][n];step=case['steps'][t-1]
                        assert len(case['steps'])==9 and case['initial']==ref['initial']
                        assert (step['item'],step['receipt'])==(i,label)
                        assert step.get('end',step['read']['state'])==step['read']['state']
                        assert step.get('protection') is None
                        assert step['prepared']!=step['read']['state']
                        if t==1:assert step['prepared']==case['initial']
                        if t>=7:
                            assert set(step['projection'])=={'m2.','m4.'}
                            for v in step['projection'].values():
                                assert v['den']>0 and v['after']<=max(1e-6,v['before']/10000)
                        else:assert step['projection'] is None
                        z=derive(step['read'],i,label,True);assert r['arms'][method]==z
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
                        for j in revisions[:max(t-7,0)]:
                            cnt['retain']+=1;cnt['forgot']+=j!=i and p[j]!=bank[j]
                        if t>7:
                            cnt['changedErr']+=('target',i//3) in errors
                            cnt['otherErr']+=('target',1-i//3) in errors
                        if t>=7:
                            for j in range(6):
                                if ('label',j) in errors and i!=j and previousPred[method][j]==bank[j]:
                                    damage[method].add(f'{name}/{j}')
                                    cnt['new']+=1;cnt['cross' if (i<3)!=(j<3) else 'same']+=1
                            for j,answer in enumerate(z['targets']):
                                if answer['raw']!=table[j]['gold'] and not any(('label',m) in errors for m in range(j*3,j*3+3)):
                                    cnt['rawClean']+=1
                        previousPred[method]=p
                        if errors:failed[method].add((seed,first,n))
                        if method==methods[0]:baseline=errors
                        cnt.update(gained=len(baseline-errors),lost=len(errors-baseline),badSteps=int(bool(errors)))
                        for g in ('all','amend' if t>=7 else 'teach',group,f'step{t}',f'order{offset}'):total[g][method].update(cnt)
    assert len(seen)==1728 and seen==set(rows) and set(doc['cells'])==set(total)
    for g,v in total.items():
        assert set(doc['cells'][g])==set(v)==tags
        for tag,c in v.items():
            assert c==Counter(doc['cells'][g][tag]),(g,tag,c)
    for tag in tags:
        x=total['amend'][tag]
        assert x['same']+x['cross']==x['new']==len(damage[tag])
        assert x['prior']==1440 and x['retain']==288 and x['complete']==576
        assert sorted(damage[tag])==doc['damage'][tag]
        assert doc['perfect'][tag]==96-len(failed[tag])
    for s in 'ab':
        assert doc['shared'][s]==sum(v in damage[s+'b'] for v in damage[s+'a'])
    aa,ab,ba,bb=[len(damage[k]) for k in ('aa','ab','ba','bb')]
    assert aa==11 and bb==0 and doc['perfect']['aa']==78 and doc['perfect']['bb']==96
    assert doc['layout']==[aa-ab,ba-bb] and doc['history']==[aa-ba,ab-bb]
    assert doc['interaction']==aa+bb-ba-ab
    delta=abs(aa-ab)+abs(ba-bb)-abs(aa-ba)-abs(ab-bb)
    expected='mixed'
    if delta>0 and (aa-ab)*(ba-bb)>0:expected='layout-'+('a' if aa>ab else 'b')
    if delta<0 and (aa-ba)*(ab-bb)>0:expected='history-'+('a' if aa>ba else 'b')
    assert expected==doc['priority']
    print('Verified four cells, 3456 writes, 1152 revisions and all paired damage events.')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results',Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results')
