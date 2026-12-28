"""Independent audit of cyclic changes and numerical checks, no production imports."""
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
    opened=[(x+y)/2>.99 for x,y in obs['coverage']]
    active=[on and i-4 in known+[slot] for i,on in enumerate(opened)]
    raw=list(map(rank,obs['score'][4:16]))
    pred=[v if active[i+4] else None for i,v in enumerate(raw)]
    old=[max(range(4),key=v.__getitem__) for v in obs['rank'][16:]]
    assert bool(e['projection'])==(slot in known)
    for z in (e['projection'] or {}).values():
        assert z['den']>0 and z['after']<=max(1e-6,z['before']/10000)
    return dict(constraint=e['constraint'],opened=opened,active=active,raw=raw,pred=pred,old=old,state=e['end'])


def count(r,p):
    v=Counter(n=1,revised=len(r['revised']))
    for k in ['m2.','m4.']:
        z=r['constraint'][k]
        v['rankFail']+=z['rank']!=12-r['labels'].count(None)
        v['normFail']+=z['relative']>1
        v['residualFail']+=z['current']>1e-6 or z['spill']>1e-6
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
        old=r['baseline'][i]==y
        v['baseItem']+=not old
        v['itemFixed']+=final and not old
        v['itemLost']+=old and not final
        if check('item',not final,i):
            v['previous' if slot!=i else 'last']+=1
            v['closedCorrect' if r['raw'][i]==y else 'rawError']+=1
            if i in r['revised']:
                v['forgot']+=1
        if i==slot:
            continue
        side='other' if (slot<6)!=(i<6) else 'same'
        prior=p['pred'][i]==y
        v['prior']+=1
        v[side+'Prior']+=1
        v[side+'Wrong']+=not final
        if prior:
            v['damage']+=not final
            v[side+'Damage']+=not final
        else:
            v['persistent']+=not final
            v['recovery']+=final
            v[side+'Recovery']+=final
    for j,gold in enumerate(r['gold']):
        ready=all(x is not None for x in r['labels'][j*3:j*3+3])
        kind='complete' if gold is not None else 'conflict' if ready else 'incomplete'
        v[kind]+=1
        y=r['answers'][j]
        old=r['oldAnswers'][j]==gold
        v['baseTarget']+=not old
        v['targetFixed']+=y==gold and not old
        v['targetLost']+=old and y!=gold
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
        if r['opened'][j]!=expected[j]:
            v['rawOpen' if r['opened'][j] else 'rawClosed']+=1
        if check('route',val!=expected[j],j):
            v['open' if val else 'closed']+=1
    v['errors']=len(errors)
    if p and slot in [i for i,a in enumerate(p['labels']) if a is not None]:
        old=p['labels'][slot]
        v['replacements']+=1
        v['priorCorrect']+=p['pred'][slot]==old
        v['preOld']+=r['before']==old
        v['preNew']+=r['before']==r['labels'][slot]
    if r['restore'] is not None:
        v['cycles']+=1
        v['sameState']+=r['restore']['sameState']
        v['drift']+=r['restore']['changed']
    return v,errors


def pairing():
    # Old right-hand triple ranks indexed by left rank, from the T1263 raw rule table.
    prior=[10,22,13,8,14,17,20,6,21,4,16,18,23,3,7,5,15,9,19,2,11,12,0,1]
    triples=[list(x) for x in product(range(4),repeat=3) if len(set(x))==3]
    result=[]
    left,right=3,5
    for _ in range(16):
        a=triples[left]
        banned=[a,[(v+1)%4 for v in a],triples[prior[left]]]
        selected=[b for b in triples if b not in banned][right]
        result.append(a+selected)
        left=(left+7)%24
        right=(right+11)%21
    return result


def sequence(j,cue,rules):
    out=[]
    for e,order in enumerate(([0,3,4,1,2,5],[0,1,3,4,5,2])):
        r=rules[8*e+j]
        first=[(6*e+(i+3*(cue-34))%6) for i in order]
        local=[(i,r[i%6]) for i in first]
        g=3*((j+e)%2)
        p=(j//2+e)%3
        k=6*e+g+p
        for y in (answer(r[g:g+3]),r[g+(p+1)%3],r[g+p]):
            local.append((k,y))
        g=3-g
        local.append((6*e+g+(p-1)%3,answer(r[g:g+3])))
        out.append(local)
    if j>=4:
        out.reverse()
    return [item for pair in zip(*out,strict=True) for item in pair]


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
    q=[[18,26,34],[18,26,35],[19,24,34],[19,24,35]]
    x=[[i,26,34] for i in [19,17,16]]+[[18,i,35] for i in [24,27,25]]
    x+=[[i,24,34] for i in [16,18,17]]+[[19,i,35] for i in [26,25,27]]
    gaps=[]
    for seed,cue in product((282000,283000),(34,35)):
        doc0=read(features/f'{seed}-c{cue}.json.gz')
        assert doc0['rules']==pairing()
        assert doc0['questions']==q+x+[[i,j,32] for i in range(16,20) for j in range(24,28)]
        assert len(doc0['rows'])==8 and doc0['historyBytes']==72 and doc0['personalBytes']==131072
        for j,record in enumerate(doc0['rows']):
            name=f'{seed}-{cue}-{j}'
            known=[]
            labels=[None]*12
            revised=[]
            previous=None
            for step,(e,pair) in enumerate(zip(record['steps'],sequence(j,cue,pairing()),strict=True),1):
                key=name+f'-{step:02}'
                assert key not in seen
                seen.add(key)
                slot,y=pair
                assert e['item']==slot and e['receipt']==y and labels[slot]!=y
                labels[slot]=y
                r=check_event(e,previous,known,slot,step)
                if slot not in known:
                    known.append(slot)
                bag=[(x[i],r['pred'][i]) for i in known if r['active'][i+4]]
                explicit=[(x[i],labels[i]) for i in known]
                r.update(slot=slot,labels=labels.copy(),revised=sorted(set(revised)-{slot}),
                         gold=targets(labels),direct=targets(r['pred']),
                         before=max(range(4),key=e['pre'].__getitem__),restore=None,
                         baseline=labels.copy(),oldAnswers=[decide(target,explicit,tables) for target in q],
                         answers=[decide(target,bag,tables) for target in q])
                if step==12:
                    front=r
                    scores=e['read']['score'][4:16]
                if step==18:
                    assert labels==front['labels']
                    def flatten(z):
                        return [v for item in z for layer in item for v in layer]
                    diff=[abs(a-b) for a,b in zip(flatten(scores),flatten(e['read']['score'][4:16]),strict=True)]
                    change=sum(r[f][i]!=v for f in ['pred','answers'] for i,v in enumerate(front[f]))
                    r['restore']=dict(changed=change,sameState=front['state']==e['end'],gap=max(diff))
                    gaps.append([max(diff),key])
                assert rows[key]==r,key
                v,errors=count(r,previous)
                if errors:
                    events[key]=dict(errors=errors)
                    first.setdefault(name,key)
                tags=['all',str(seed),str(cue),f'{seed}-{cue}','revise' if step>=13 else 'teach',f's{step:02}','B' if j>=4 else 'A']
                if step>=13:
                    tags.append('swap' if step<=14 else 'conflict' if step<=16 else 'restore' if step<=18 else 'other')
                for g in tags:
                    groups[g].update(v)
                    (fail if errors else clean)[g].add(name)
                if step>=13:
                    revised.append(slot)
                previous=r
    assert len(seen)==640 and seen==set(rows)
    assert len(gaps)==32 and max(gaps)==doc['returnGap']
    assert first==doc['first'] and events==doc['events']
    assert set(doc['groups'])==set(groups)
    for k,v in groups.items():
        v['perfect']=len(clean[k]-fail[k])
        assert v==Counter(doc['groups'][k]),k
    g=groups['all']
    stable=not (g['rankFail']+g['residualFail']+g['normFail'])
    behavior=not first and not g['drift'] and g['itemLost']+g['targetLost']==0
    assert doc['behavior']==behavior and doc['stable']==stable and doc['keep']==(stable and behavior)
    for site in ['m2.','m4.']:
        for metric in ['condition','current','spill','step','replace','relative']:
            best=None
            for k in sorted(rows):
                value=rows[k]['constraint'][site][metric]
                if value is not None and (best is None or value>=best[0]):
                    best=[value,k]
            assert doc['peaks'][site][metric]==best
    print('Verified 640 updates, restoration cycles, explicit control and all checks.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(*map(Path,sys.argv[1:])) if len(sys.argv)>1 else audit(ROOT/'results')
