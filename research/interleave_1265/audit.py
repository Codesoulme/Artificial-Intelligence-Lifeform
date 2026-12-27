"""Audit using the original per-environment event logs, no experiment imports."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
import sys
import json
import gzip
import hashlib

ROOT=Path(__file__).resolve().parent


def read(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def archive(where,k):
    p=ROOT.parent/where/'results'
    assert hashlib.sha256((p/k).read_bytes()).hexdigest()==read(p/'records.json')[k]
    return read(p/k)


def rank(pair):
    v=list(map(sum,zip(*pair,strict=True)))
    return max(range(4),key=v.__getitem__)


def answer(values):
    left=set(range(4))-set(values)
    if len(values)==3 and len(left)==1:
        return left.pop()


def targets(values):
    return [answer(values[i:i+3]) for i in range(0,len(values),3)]


def decide(q,bag,fit):
    results=set()
    for m in fit[str(q[2])]['winners']:
        selected=[]
        for x,v in bag:
            t=int(''.join('1' if a==b else '0' for a,b in zip(q,x)),2)
            assert t<6
            if m&(2**t):
                selected.append(v)
        results.add(answer(selected))
    return results.pop() if len(results)==1 else None


def check_event(e,previous,known,slot,step):
    obs=e['read']
    assert obs['state']==e['end'] and e['prepared']!=e['end']
    assert all(x<=bound for x,bound in zip(obs['gaps'],[1e-6,1e-4,1e-6],strict=True))
    active=[(x+y)/2>.99 for x,y in obs['coverage']]
    raw=list(map(rank,obs['score'][4:16]))
    pred=[v if active[i+4] else None for i,v in enumerate(raw)]
    old=[max(range(4),key=v.__getitem__) for v in obs['rank'][16:]]
    cand=[None]*12
    d=e['diagnostic']
    assert bool(d)==bool(known)
    changed=[]
    for j,k in enumerate(known):
        before=rank(d['before'][j])
        assert before==previous['raw'][k]
        cand[k]=rank(d['candidate'][j])
        if k!=slot and before!=cand[k]:
            changed.append(k)
    if step>1:
        assert (d['trial']!=e['end'])==bool(changed)
    assert bool(changed)==bool(e['protection'])
    for z in (e['protection'] or {}).values():
        assert z['rank']==len(set(known+[slot])) and z['spill']<=1e-6 and z['stay']<=1e-6
    assert bool(e['projection'])==(slot in known)
    for z in (e['projection'] or {}).values():
        assert z['den']>0 and z['after']<=max(1e-6,z['before']/10000)
    return dict(candidate=cand,active=active,raw=raw,pred=pred,old=old,changes=sorted(changed),state=e['end'])


def count(r,p):
    v=Counter(n=1,calls=int(bool(r['changes'])),revised=len(r['revised']))
    errors=[]
    def check(label,is_bad,position):
        if is_bad:
            errors.append(label+str(position))
        return is_bad
    slot=r['slot']
    for i,y in enumerate(r['labels']):
        if y is None:
            continue
        final=r['pred'][i]==y
        if check('item',not final,i):
            v['previous' if slot!=i else 'last']+=1
            v['closedCorrect' if r['raw'][i]==y else 'rawError']+=1
            if i in r['revised']:
                v['forgot']+=1
        if i==slot:
            continue
        side='other' if (slot<6)!=(i<6) else 'same'
        prior=p['pred'][i]==y
        trial=r['candidate'][i]==y
        v['prior']+=1
        v[side+'Prior']+=1
        v[side+'Wrong']+=not final
        if prior:
            v['damage']+=not final
            v[side+'Damage']+=not final
            v['candidateDamage']+=not trial
            v['prevented']+=not trial and final
        else:
            v['persistent']+=not final
            v['recovery']+=final
            v[side+'Recovery']+=final
            v['candidateRecovery']+=trial
            v['blocked']+=trial and not final
        v['induced']+=trial and not final
    for j,gold in enumerate(r['gold']):
        ready=all(x is not None for x in r['labels'][j*3:j*3+3])
        kind='complete' if gold is not None else 'conflict' if ready else 'incomplete'
        v[kind]+=1
        y=r['answers'][j]
        v['selectionDiff']+=y!=r['direct'][j]
        v['directWrong']+=r['direct'][j]!=gold
        if check('target',y!=gold,j):
            v[kind+'Wrong' if y is not None else 'miss']+=1
            v['otherTarget' if (slot<6)!=(j<2) else 'sameTarget']+=1
    for j,val in enumerate(r['old']):
        if check('old',val!=j%4,j):
            v['old']+=1
    expected=[False]*4+[v is not None for v in r['labels']]+[False]*16
    for j,val in enumerate(r['active']):
        if check('route',val!=expected[j],j):
            v['open' if val else 'closed']+=1
    v['errors']=len(errors)
    v['refDiff']=sum(a!=b for a,b in zip(r['labels']+r['gold'],r['pred']+r['answers'],strict=True))
    return v,errors


def audit(root,features=None):
    features=features or root
    rows=read(root/'decisions.json.gz')
    doc=read(root/'score.json')
    tables=archive('pool_1264','fit.json')['curve']['24']
    groups=defaultdict(Counter)
    clean=defaultdict(set)
    fail=defaultdict(set)
    events={}
    first={}
    seen=set()
    for seed,cue in product((282000,283000),(34,35)):
        doc0=read(features/f'{seed}-c{cue}.json.gz')
        controls=[archive('fresh_1263',f'{seed}-c{cue}-b{k}.json.gz')['branches']['early'] for k in (0,1)]
        q=[c['questions'][i] for c in controls for i in (0,1)]
        x=[item for c in controls for item in c['questions'][2:8]]
        assert doc0['questions']==q+x+[[i,j,32] for i in range(16,20) for j in range(24,28)]
        assert len(doc0['rows'])==8 and doc0['historyBytes']==72 and doc0['personalBytes']==131072
        for j,record in enumerate(doc0['rows']):
            name=f'{seed}-{cue}-{j}'
            a,b=[c['rows'][j] for c in controls]
            assert record['initial']==a['initial']==b['initial']
            sources=[e for pair in zip(a['steps'],b['steps'],strict=True) for e in pair]
            assert len(sources)==18
            known=[]
            labels=[None]*12
            ref=[None]*12
            revised=[]
            previous=None
            for step,(e,control) in enumerate(zip(record['steps'],sources,strict=True),1):
                key=name+f'-{step:02}'
                assert key not in seen
                seen.add(key)
                offset=0 if step%2 else 6
                slot=control['item']+offset
                assert e['item']==slot and e['receipt']==control['receipt']
                if step==1:
                    assert all(e[k]==control[k] for k in ['end','pre','native','prepared'])
                labels[slot]=control['receipt']
                read0=control['read']
                active=[sum(pair)>1.98 for pair in read0['coverage']]
                assert all(y.index(max(y))==i%4 for i,y in enumerate(read0['rank'][8:]))
                assert active==[False]*2+[v is not None for v in labels[offset:offset+6]]+[False]*16
                for i,pair in enumerate(read0['score'][2:8]):
                    ref[offset+i]=rank(pair) if active[i+2] else None
                assert ref==labels
                r=check_event(e,previous,known,slot,step)
                if slot not in known:
                    known.append(slot)
                bag=[(x[i],r['pred'][i]) for i in known if r['active'][i+4]]
                r.update(slot=slot,labels=labels.copy(),revised=revised.copy(),ref=ref.copy(),
                         gold=targets(labels),refAnswers=targets(ref),direct=targets(r['pred']),
                         answers=[decide(target,bag,tables) for target in q])
                assert rows[key]==r,key
                v,errors=count(r,previous)
                if errors or r['changes']:
                    events[key]=dict(errors=errors,changes=r['changes'])
                if errors:
                    first.setdefault(name,key)
                for g in ('all',str(seed),str(cue),f'{seed}-{cue}','revise' if step>=13 else 'teach',f's{step:02}'):
                    groups[g].update(v)
                    (fail if errors else clean)[g].add(name)
                if step>=13:
                    revised.append(slot)
                previous=r
    assert len(seen)==576 and seen==set(rows)
    assert first==doc['first'] and events==doc['events']
    assert set(doc['groups'])==set(groups)
    for k,v in groups.items():
        v['perfect']=len(clean[k]-fail[k])
        assert v==Counter(doc['groups'][k]),k
    assert doc['keep']==(not first and not groups['all']['blocked'] and not groups['all']['refDiff'])
    print('Verified 576 joint writes and paired separate readbacks.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(*map(Path,sys.argv[1:])) if len(sys.argv)>1 else audit(ROOT/'results')
