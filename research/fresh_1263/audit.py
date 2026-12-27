"""Fresh-stream audit. No imports from the generator, scorer or inference code."""
from collections import Counter, defaultdict
from itertools import permutations,product
from pathlib import Path
from random import Random
import json,gzip,sys

ROOT=Path(__file__).resolve().parent
ARMS=('late','early')


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def reconstruct():
    a=list(permutations(range(4),3))
    forbidden={x:{x,tuple((v+1)%4 for v in x)} for x in a}
    for seed in [123100,123400,124200,124500,124800,125000,125400]:
        b=a.copy()
        gen=Random(seed)
        for trial in range(100000):
            gen.shuffle(b)
            if all(v not in forbidden[u] for u,v in zip(a,b)):
                break
        else:
            raise ValueError('failed to recover earlier pairing')
        for u,v in zip(a,b):
            forbidden[u].add(v)
    gen=Random(126300)
    pools={x:[z for z in a if z not in forbidden[x]] for x in a}
    for pool in pools.values():
        gen.shuffle(pool)
    inverse={}
    # Iterate the augmenting path search with an explicit stack.
    for root in a:
        stack=[(root,iter(pools[root]))]
        prior={}
        while stack:
            current,options=stack[-1]
            nxt=next(options,None)
            if nxt is None:
                stack.pop()
                continue
            if nxt in prior:
                continue
            prior[nxt]=current
            if nxt in inverse:
                child=inverse[nxt]
                stack.append((child,iter(pools[child])))
                continue
            while True:
                who=prior[nxt]
                old=next((z for z in inverse if inverse[z]==who),None)
                inverse[nxt]=who
                if old is None:
                    break
                nxt=old
            break
        assert len(inverse)==a.index(root)+1
    values=[list(inverse[y]+y) for y in a]
    gen.shuffle(values)
    assert {tuple(row[:3]) for row in values}=={tuple(row[3:]) for row in values}==set(a)
    assert not any(tuple(row[3:]) in forbidden[tuple(row[:3])] for row in values)
    return values


def order(n,cue):
    pattern=([0,1,3,2,4,5],[0,3,4,1,5,2],[0,3,1,4,5,2])[n//8]
    teach=[(i+3*(cue-34))%6 for i in pattern]
    index=(n//2+n//8)%3
    base=3 if n%2==0 else 0
    return teach+[base+index,base+(index-1)%3,3-base+(index+1)%3]


def rank(pair):
    v=[sum(z) for z in zip(*pair,strict=True)]
    return v.index(max(v))


def check_arm(e,previous,r,mode,t,prior):
    d=e['diagnostic']
    obs=e['read']
    assert obs['state']==e['end'] and e['end']!=e['prepared']
    assert bool(d)==(t>6 or (t>=2 and mode=='early'))
    assert bool(e['projection'])==(t>6)
    if t>6:
        for z in e['projection'].values():
            assert z['den']>0 and z['after']<=max(1e-6,z['before']*1e-4)
    active=[(u+v)/2>.99 for u,v in obs['coverage']]
    raw=[rank(pair) for pair in obs['score'][2:8]]
    old=[max(range(4),key=x.__getitem__) for x in obs['rank'][8:]]
    pred=[v if active[j+2] else None for j,v in enumerate(raw)]
    answers=[]
    for side in [pred[:3],pred[3:]]:
        absent=set(range(4))-set(side)
        answers.append(absent.pop() if len(absent)==1 else None)
    cand=[None]*6
    alarm=[]
    for j in prior:
        if d is None:
            cand[j]=raw[j]
        else:
            pos=prior.index(j)
            assert rank(d['before'][pos])==previous['raw'][j]
            cand[j]=rank(d['candidate'][pos])
            if r['slot']!=j and cand[j]!=previous['raw'][j]:
                alarm.append(j)
    assert bool(e['protection'])==bool(alarm)
    if alarm:
        assert e['end']!=d['trial']
        for z in e['protection'].values():
            assert z['rank']==min(6,t) and z['spill']<=1e-6 and z['stay']<=1e-6
    elif d:
        assert d['trial']==e['end'] and all(cand[j]==raw[j] for j in prior)
    assert r['arms'][mode]==dict(active=active,raw=raw,pred=pred,state=e['end'],candidate=cand,
                                 changed=sorted(alarm),targets=answers,old=old)
    bank=r['labels']
    c=Counter(n=1,calls=int(bool(alarm)))
    errors=set()
    for j,y in enumerate(bank):
        if y is None:
            continue
        if y!=pred[j]:
            errors.add(f'item{j}')
            if r['slot']==j:
                c['last']+=1
            else:
                c['previous']+=1
        if r['slot']==j:
            continue
        c['prior']+=1
        if j in r['prior']:
            c['revised']+=1
            c['forgot']+=int(y!=pred[j])
        a,b,g=previous['pred'][j]==y,cand[j]==y,pred[j]==y
        if a:
            c['candidateDamage']+=int(not b)
            c['damage']+=int(not g)
            c['prevented']+=int(not b and g)
        else:
            c['candidateRecovery']+=int(b)
            c['recovery']+=int(g)
            c['blocked']+=int(b and not g)
        c['induced']+=int(b and not g)
    for i,value in enumerate(answers):
        target=r['table'][i]
        c[target['kind']]+=1
        if value!=target['gold']:
            errors.add(f'target{i}')
            c['miss' if value is None else target['kind']+'Err']+=1
    for i,v in enumerate(old):
        if v!=i%4:
            c['old']+=1
            errors.add(f'old{i}')
    for i,(a,b) in enumerate(zip(active,[False]*2+[x is not None for x in bank]+[False]*16,strict=True)):
        if a!=b:
            c['route']+=1
            errors.add(f'route{i}')
    return errors,c


def audit(out,features=ROOT/'results'):
    rules=reconstruct()
    rows=read(out/'decisions.json.gz')
    report=read(out/'score.json')
    checked=set()
    forks=[]
    events={}
    tallies=defaultdict(Counter)
    bad=defaultdict(set)
    sequences=defaultdict(set)
    for seed,cue,block in product((282000,283000),(34,35),range(3)):
        doc=read(features/f'{seed}-c{cue}-b{block}.json.gz')
        assert doc['rules']==rules
        x,y=((16,24),(17,26),(18,27))[block]
        xs=[[18,19,17],[19,16,18],[16,17,19]][block]
        ys=[[27,25,26],[25,27,24],[26,24,25]][block]
        queries=[[x,y,34],[x,y,35]]+[[z,y,34] for z in xs]+[[x,z,35] for z in ys]
        queries+=[[a,b,32] for a in (16,17,18,19) for b in (24,25,26,27)]
        for alg in ARMS:
            v=doc['branches'][alg]
            assert v['questions']==queries and v['historyBytes']==36 and len(v['rows'])==8
        for j in range(8):
            n=j+8*block
            seq=order(n,cue)
            rule=rules[n]
            bank=[None]*6
            prev={m:None for m in ARMS}
            separate=False
            start=f'{seed}-{cue}-{n:02}'
            episodes={m:doc['branches'][m]['rows'][j] for m in ARMS}
            assert episodes['late']['initial']==episodes['early']['initial']
            for step,slot in enumerate(seq,1):
                key=start+'-'+str(step)
                assert key not in checked
                checked.add(key)
                r=rows[key]
                receipt=rule[slot]
                side=3*(slot//3)
                if step<7 and slot==seq[6]:
                    receipt=rule[side+(slot+1)%3]
                if step>=8:
                    receipt=(set(range(4))-set(bank[side:side+3])).pop()
                assert bank[slot]!=receipt
                bank[slot]=receipt
                assert r['slot']==slot and r['labels']==bank and r['prior']==seq[6:step-1]
                for i,b in enumerate([bank[:3],bank[3:]]):
                    kind='early' if None in b else 'complete' if len(set(b))==3 else 'conflict'
                    assert r['table'][i]==dict(kind=kind,gold=min(set(range(4))-set(b)) if kind=='complete' else None)
                pair={m:episodes[m]['steps'][step-1] for m in ARMS}
                if not separate:
                    a,b=pair['late'],pair['early']
                    assert all(a[x]==b[x] for x in ('prepared','pre','native','projection'))
                    if step<=6 and b['protection']:
                        assert a['end']==b['diagnostic']['trial']
                        separate=True
                        forks.append(key)
                    else:
                        assert a['end']==b['end'] and a['read']==b['read']
                assert r['fork']==separate
                for m in ARMS:
                    e=pair[m]
                    assert (e['item'],e['receipt'])==(slot,receipt)
                    errors,c=check_arm(e,prev[m],r,m,step,seq[:min(step-1,6)])
                    if m=='late':
                        old=errors
                    c['fixed']=len(old-errors)
                    c['lost']=len(errors-old)
                    for g in ('all','teach' if step<=6 else 'revise',str(seed),str(cue),
                              'b'+str(block),f'{seed}-{cue}-b{block}'):
                        name=g+'-'+m
                        tallies[name].update(c)
                        sequences[name].add(start)
                        if errors:
                            bad[name].add(start)
                    if errors or e['protection']:
                        events.setdefault(key,{})[m]=dict(errors=sorted(errors),trigger=r['arms'][m]['changed'])
                prev=r['arms']
    assert len(checked)==864 and set(rows)==checked and forks==report['forks']
    assert events==report['events'] and set(tallies)==set(report['groups'])
    for g,c in tallies.items():
        c['perfect']=len(sequences[g]-bad[g])
        assert c==Counter(report['groups'][g]),g
    keep=not bad['all-early'] and not tallies['all-early']['blocked']
    assert report['keep']==keep and report['gain']==(keep and bool(bad['all-late']))
    print('Verified curriculum, coordinates, state forks, 1728 writes and all paired metrics.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(*map(Path,sys.argv[1:])) if len(sys.argv)>1 else audit(ROOT/'results')
