"""Score fresh paired runs. Only the evaluator receives the evolving label table."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
from fractions import Fraction as Q
import gzip,hashlib,json,sys,time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from ties_1260.readout import predict
from fresh_1263.environment import layout,schedule,feedback

MODES=('late','early')
CONFIGS=tuple(product((282000,283000),(34,35),range(3)))


def read(p):
    buf=p.read_bytes()
    return json.loads(gzip.decompress(buf) if p.suffix=='.gz' else buf)


def digest(p):
    data=p.read_bytes()
    return hashlib.sha256(data if p.suffix=='.gz' else data.replace(b'\r\n',b'\n')).hexdigest()


def top(pair):
    a,b=pair
    assert len(a)==len(b)==4
    return max(range(4),key=lambda i:Q(a[i])+Q(b[i]))


def decode(e,order,previous,slot,enable,params):
    obs=e['read']
    assert obs['state']==e['end'] and e['end']!=e['prepared']
    active=[sum(v)>1.98 for v in obs['coverage']]
    raw=[top(v) for v in obs['score'][2:8]]
    pred=[a if active[i+2] else None for i,a in enumerate(raw)]
    targets=[predict([pred[s:s+3].count(i) for i in range(4)],params)['answer'] for s in (0,3)]
    old=[x.index(max(x)) for x in obs['rank'][8:]]
    assert len(active)==24 and len(old)==16
    candidate=[None]*6
    changed=[]
    d=e['diagnostic']
    assert bool(d)==enable
    if enable:
        assert len(d['before'])==len(d['candidate'])==len(order)
        for j,i in enumerate(order):
            assert top(d['before'][j])==previous['raw'][i]
            candidate[i]=top(d['candidate'][j])
            if i!=slot and candidate[i]!=previous['raw'][i]:
                changed.append(i)
        if not changed:
            assert d['trial']==e['end'] and all(raw[i]==candidate[i] for i in order)
        else:
            assert d['trial']!=e['end']
            assert set(e['protection'])=={'m2.','m4.'}
            for v in e['protection'].values():
                assert v['rank']==len(set(order+[slot])) and max(v['spill'],v['stay'])<=1e-6
    else:
        for i in order:
            candidate[i]=raw[i]
    assert bool(changed)==bool(e['protection'])
    if slot in order:
        assert set(e['projection'])=={'m2.','m4.'}
        for v in e['projection'].values():
            assert v['den']>0 and v['after']<=max(1e-6,v['before']/10000)
    else:
        assert e['projection'] is None
    return dict(state=e['end'],pred=pred,active=active,targets=targets,old=old,
                raw=raw,candidate=candidate,changed=sorted(changed))


def compare(features):
    prior=HERE.parent/'ties_1260/results'
    assert digest(prior/'weights.json')==read(prior/'records.json')['weights.json']
    params=read(prior/'weights.json')
    rows={}
    rules=None
    identities={}
    for seed,cue,block in CONFIGS:
        doc=read(features/f'{seed}-c{cue}-b{block}.json.gz')
        assert (doc['seed'],doc['cue'],doc['block'])==(seed,cue,block)
        if rules is None:
            rules=doc['rules']
        assert rules==doc['rules'] and len(rules)==24
        arms=doc['branches']
        for m in MODES:
            branch=arms[m]
            assert branch['historyBytes']==36 and branch['personalBytes']==131072
            assert len(branch['rows'])==8 and max(branch['keyGap'],branch['reverseGap'])<=1e-6
            assert branch['questions']==layout(block)+[[x,y,32] for x in range(16,20) for y in range(24,28)]
            meta=[branch[k] for k in ('identity','extra','projection')]
            assert identities.setdefault(seed,meta)==meta
        for k in range(8):
            n=8*block+k
            cases={m:arms[m]['rows'][k] for m in MODES}
            assert cases['late']['initial']==cases['early']['initial']
            assert all(len(v['steps'])==9 for v in cases.values())
            order=[]
            prior_changes=[]
            labels=[None]*6
            last={m:None for m in MODES}
            fork=False
            for i,slot in enumerate(schedule(n,cue)):
                key=f'{seed}-{cue}-{n:02}-{i+1}'
                events={m:cases[m]['steps'][i] for m in MODES}
                receipt=feedback(n,slot,i,rules[n],cue)
                assert all((slot,receipt)==(e['item'],e['receipt']) for e in events.values())
                assert (slot in order)==(i>=6) and receipt!=labels[slot] and slot not in prior_changes
                result={m:decode(events[m],order,last[m],slot,i>=6 or (m=='early' and i>0),params)
                        for m in MODES}
                if not fork:
                    a,b=events['late'],events['early']
                    for field in ('pre','native','prepared','projection'):
                        assert a[field]==b[field]
                    if i<6 and result['early']['changed']:
                        assert b['diagnostic']['trial']==a['end']
                        fork=True
                    else:
                        assert a['read']==b['read'] and a['end']==b['end']
                        if i>=6:
                            assert a['diagnostic']==b['diagnostic'] and a['protection']==b['protection']
                labels[slot]=receipt
                table=[]
                for y in (labels[:3],labels[3:]):
                    kind='early' if None in y else 'conflict' if len(set(y))<3 else 'complete'
                    table.append(dict(kind=kind,gold=6-sum(y) if kind=='complete' else None))
                rows[key]=dict(slot=slot,labels=labels.copy(),table=table,arms=result,
                               prior=prior_changes.copy(),fork=fork)
                last=result
                if i<6:
                    order.append(slot)
                else:
                    prior_changes.append(slot)
    assert len(rows)==864
    return rows


def assess(r,m,last):
    v=r['arms'][m]
    counts=Counter(n=1,calls=int(bool(v['changed'])))
    bad=set()
    slot=r['slot']
    for j,y in enumerate(r['labels']):
        if y is None:
            continue
        if j!=slot:
            counts['prior']+=1
            a=last['pred'][j]
            b=v['candidate'][j]
            c=v['pred'][j]
            assert b is not None
            counts['damage']+=int(a==y!=c)
            counts['recovery']+=int(a!=y==c)
            counts['candidateDamage']+=int(a==y!=b)
            counts['prevented']+=int(a==y!=b and c==y)
            counts['candidateRecovery']+=int(a!=y==b)
            counts['blocked']+=int(a!=y==b and c!=y)
            counts['induced']+=int(b==y!=c)
        if v['pred'][j]!=y:
            bad.add('item'+str(j))
            counts['last' if j==slot else 'previous']+=1
            counts['forgot']+=int(j in r['prior'])
    counts['revised']=len(r['prior'])
    for j,q in enumerate(r['table']):
        answer=v['targets'][j]
        counts[q['kind']]+=1
        if answer!=q['gold']:
            bad.add('target'+str(j))
            counts['miss' if answer is None else q['kind']+'Err']+=1
    for j,y in enumerate(v['old']):
        if y!=j%4:
            counts['old']+=1
            bad.add('old'+str(j))
    for j,on in enumerate(v['active']):
        if on!=(2<=j<8 and r['labels'][j-2] is not None):
            counts['route']+=1
            bad.add('route'+str(j))
    return counts,bad


def score(rows):
    groups=defaultdict(Counter)
    failures=defaultdict(set)
    events={}
    forks=[]
    for key,r in sorted(rows.items()):
        seed,cue,n,t=key.split('-')
        prev=None if t=='1' else rows[key[:-1]+str(int(t)-1)]
        if r['fork'] and not prev['fork']:
            forks.append(key)
        results={m:assess(r,m,prev['arms'][m] if prev else None) for m in MODES}
        for m,(v,bad) in results.items():
            baseline=results['late'][1]
            v.update(fixed=len(baseline-bad),lost=len(bad-baseline))
            for group in ('all','teach' if int(t)<=6 else 'revise',seed,cue,
                          'b'+str(int(n)//8),seed+'-'+cue+'-b'+str(int(n)//8)):
                name=group+'-'+m
                groups[name].update(v)
                if bad:
                    failures[name].add(key[:-2])
            if bad or r['arms'][m]['changed']:
                events.setdefault(key,{})[m]=dict(errors=sorted(bad),trigger=r['arms'][m]['changed'])
    for g,v in groups.items():
        size=6 if g.startswith('teach') else 3 if g.startswith('revise') else 9
        v['perfect']=v['n']//size-len(failures[g])
    main=groups['all-early']
    assert main['n']==864 and main['prior']==2880 and main['revised']==288
    keep=main['perfect']==96 and main['lost']==0 and main['blocked']==0
    return dict(groups={k:dict(v) for k,v in groups.items()},forks=forks,events=events,
                keep=keep,gain=keep and main['fixed']>0)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    rows=compare(Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results')
    doc=score(rows)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=HERE/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        root.mkdir(exist_ok=True)
        for k,v in [('score.json',doc),('decisions.json.gz',rows),('timing.json',dict(ns=duration))]:
            data=(json.dumps(v,sort_keys=True,indent=2)+'\n').encode()
            with (root/k).open('xb') as fp:
                fp.write(gzip.compress(data,mtime=0) if k.endswith('.gz') else data)
    print('Verified 96 paired fresh histories',doc['keep'],doc['gain'])
