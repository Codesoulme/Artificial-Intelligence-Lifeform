"""Choose one shared layer mix on an earlier curriculum, then freeze it."""
from fractions import Fraction as Q
from pathlib import Path
from itertools import product
from collections import Counter
import sys,json,gzip,hashlib,time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from ties_1260.readout import predict
SEEDS=(282000,283000)
CUES=(34,35)
TAGS=('aa','ab','ba','bb')


def read(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def digest(p):
    data=p.read_bytes()
    return hashlib.sha256(data if p.suffix=='.gz' else data.replace(b'\r\n',b'\n')).hexdigest()


def load(folder,k):
    root=HERE.parent/folder/'results'
    assert digest(root/k)==read(root/'records.json')[k]
    return read(root/k)


def exact(pair):
    a,b=pair
    numbers=[x.as_integer_ratio() for x in a+b]
    scale=max(d for _,d in numbers)
    integers=[n*(scale//d) for n,d in numbers]
    return integers[:4],integers[4:],scale


def values(pair,p):
    a,b,_=pair
    return [p*x+(100-p)*y for x,y in zip(a,b,strict=True)]


def train():
    points=[]
    for seed,cue in product(SEEDS,CUES):
        raw=load('stream_1248',f'{seed}-c{cue}-clear.json.gz')
        for episode in raw['rows']:
            bank={}
            for e in episode['steps']:
                bank[e['item']]=e['receipt']
                for j,y in bank.items():
                    points.append((exact(e['read']['score'][j+2]),y))
    assert len(points)==2592
    gaps=[]
    for p in range(101):
        worst=100.
        for pair,y in points:
            v=values(pair,p)
            correct=v.pop(y)
            worst=min(worst,(correct-max(v))/(100*pair[2]))
        gaps.append(worst)
    pick=max(range(101),key=lambda p:(gaps[p],-abs(p-50),-p))
    return dict(mix=pick,equal=50,second=100,fourth=0,reverse=100-pick),gaps


def sources(tag,seed,cue):
    src={'aa':'successive_1250','bb':'shift_1254'}.get(tag,'cross_1255')
    name=f'{seed}-c{cue}-'
    plain=load(src,name+(tag if src=='cross_1255' else 'clear')+'.json.gz')
    changed=seed==283000 and tag[1]=='a'
    updated=load('trigger_1257',name+tag+'-when.json.gz') if changed else plain
    return plain,updated


def replay(weights):
    memory=load('trigger_1257','decisions.json.gz')
    targets=load('learned_1258','decisions.json.gz')
    params=load('ties_1260','weights.json')
    records={}
    for tag,seed,cue in product(TAGS,SEEDS,CUES):
        raw,updated=sources(tag,seed,cue)
        for n in range(24):
            last=[None]*6
            for step in range(1,10):
                key=f'{tag}-{seed}-{cue}-{n:02}-{step}'
                ref=memory[key]
                prior=ref['arms']['when']
                event=(raw if step<=6 else updated)['rows'][n]['steps'][step-1]
                obs=event['read']
                slot=event['item']
                last[slot]=step
                assert obs['state']==prior['state'] and ref['slot']==slot
                assert ref['labels'][slot]==event['receipt']
                active=[sum(v)>1.98 for v in obs['coverage']]
                assert active==prior['active']
                assert active==[False,False]+[x is not None for x in last]+[False]*16
                assert prior['protected'][6:]==[j%4 for j in range(16)]
                scores=obs['score'][2:8]
                exacts=[exact(v) for v in scores]
                arms={}
                for m,p in weights.items():
                    pred=[]
                    for j,x in enumerate(exacts):
                        v=values(x,p)
                        pred.append(v.index(max(v)) if active[2+j] else None)
                    answers=[predict([pred[start:start+3].count(y) for y in range(4)],params)['answer']
                             for start in (0,3)]
                    arms[m]=dict(pred=pred,targets=answers)
                assert all(v is None or v==prior['protected'][j] for j,v in enumerate(arms['equal']['pred']))
                for j,x in enumerate(arms['equal']['targets']):
                    assert x==targets[f'{key}-when-{j}']['answers']['shared']
                records[key]=dict(slot=slot,labels=ref['labels'],prior=ref['priorChanges'],
                                  last=list(last),table=ref['table'],scores=scores,arms=arms)
    assert len(records)==3456
    return records


def interval(records):
    endpoints=[Q(0),Q(1)]
    strict=[False,False]
    witness=[None,None]
    impossible=[]
    for key,r in sorted(records.items()):
        for j,y in enumerate(r['labels']):
            if y is None:
                continue
            a,b,_=exact(r['scores'][j])
            for rival in range(4):
                if rival==y:
                    continue
                second=a[y]-a[rival]
                fourth=b[y]-b[rival]
                slope=second-fourth
                tag=f'{key}/{j}/{rival}'
                open_end=rival<y
                if max(second,fourth)<int(open_end):
                    impossible.append(tag)
                if not slope:
                    continue
                bound=Q(-fourth,slope)
                side=int(slope<0)
                if (bound>endpoints[0] if not side else bound<endpoints[1]) or (
                        bound==endpoints[side] and open_end and not strict[side]):
                    endpoints[side]=bound
                    strict[side]=open_end
                    witness[side]=tag
    feasible=not impossible and (endpoints[0]<endpoints[1] or
                                  (endpoints[0]==endpoints[1] and not any(strict)))
    return dict(endpoints=list(map(str,endpoints)),strict=strict,witness=witness,
                impossible=impossible,feasible=feasible)


def errors(r,m):
    err=set()
    for j,y in enumerate(r['labels']):
        if y!=r['arms'][m]['pred'][j]:
            err.add('item'+str(j))
    for j,x in enumerate(r['table']):
        if x['gold']!=r['arms'][m]['targets'][j]:
            err.add('target'+str(j))
    return err


def score(w,gaps,rows):
    groups={}
    differences={}
    for m in w:
        for group in (*TAGS,'all'):
            counts=Counter()
            failed=set()
            for key,r in sorted(rows.items()):
                if group!='all' and key[:2]!=group:
                    continue
                wrong=errors(r,m)
                old=errors(r,'equal')
                if wrong:
                    failed.add(key[:-2])
                if group=='all' and (wrong or old):
                    differences.setdefault(key,{})[m]=sorted(wrong)
                counts.update(steps=1,last=int('item'+str(r['slot']) in wrong),
                              fixed=len(old-wrong),lost=len(wrong-old),old=0,route=0)
                for j,y in enumerate(r['labels']):
                    if y is None:
                        continue
                    counts['read']+=1
                    if j!=r['slot']:
                        counts['prior']+=1
                        counts['priorErr']+=int('item'+str(j) in wrong)
                    if j in r['prior']:
                        counts['revised']+=1
                        counts['forgot']+=int('item'+str(j) in wrong)
                for j,goal in enumerate(r['table']):
                    kind=goal['kind']
                    counts[kind]+=1
                    if 'target'+str(j) in wrong:
                        counts['miss' if r['arms'][m]['targets'][j] is None else kind+'Err']+=1
            counts['perfect']=(384 if group=='all' else 96)-len(failed)
            groups[group+'-'+m]=dict(counts)
    base=groups['all-equal']
    assert base['last']+base['priorErr']==5 and base['miss']==4
    main=groups['all-mix']
    passes=main['perfect']==384 and main['fixed']==9 and main['lost']==0
    return dict(weights=w,gaps=gaps,interval=interval(rows),groups=groups,differences=differences,passes=passes)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    w,gaps=train()
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        root.mkdir(exist_ok=True)
        with (root/'weights.json').open('xb') as f:
            f.write((json.dumps(w,sort_keys=True,indent=2)+'\n').encode())
    rows=replay(w)
    doc=score(w,gaps,rows)
    timing=dict(ns=time.perf_counter_ns()-start)
    if len(sys.argv)==1:
        root=HERE/'results'
        assert rows==read(root/'decisions.json.gz') and w==read(root/'weights.json')
        assert doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        for k,v in [('score.json',doc),('decisions.json.gz',rows),('timing.json',timing)]:
            data=(json.dumps(v,sort_keys=True,indent=2)+'\n').encode()
            with (root/k).open('xb') as fp:
                fp.write(gzip.compress(data,mtime=0) if k.endswith('.gz') else data)
    print('Verified 3456 steps, 101 training settings and continuous interval.',doc['passes'])
