"""T1262. Compare nine-step runs to the previous update rule."""
from collections import Counter,defaultdict
from pathlib import Path
from fractions import Fraction as Q
import gzip,hashlib,json,sys,time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from ties_1260.readout import predict

BATCHES=(('aa',34,8),('aa',35,8),('ba',35,0))
MODES=('base','fit','early','earlyFit')


def read(p):
    data=p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix=='.gz' else data)


def digest(p):
    data=p.read_bytes()
    return hashlib.sha256(data if p.suffix=='.gz' else data.replace(b'\r\n',b'\n')).hexdigest()


def load(folder,k):
    root=HERE.parent/folder/'results'
    assert digest(root/k)==read(root/'records.json')[k]
    return read(root/k)


def top(scores,p=50):
    x,y=scores
    return max(range(4),key=lambda j:p*Q(x[j])+(100-p)*Q(y[j]))


def decode(obs,w,params):
    on=[sum(v)>1.98 for v in obs['coverage']]
    pred=[top(obs['score'][j+2],w) if on[j+2] else None for j in range(6)]
    answers=[predict([pred[s:s+3].count(q) for q in range(4)],params)['answer'] for s in (0,3)]
    old=[z.index(max(z)) for z in obs['rank'][8:]]
    return dict(pred=pred,targets=answers,old=old,active=on)


def compare(features):
    old=load('blend_1261','decisions.json.gz')
    states=load('trigger_1257','decisions.json.gz')
    mix=load('blend_1261','weights.json')['mix']
    assert mix==57
    params=load('ties_1260','weights.json')
    live={}
    for tag,cue,start in BATCHES:
        fn=f'283000-c{cue}-{tag}.json.gz'
        doc=read(features/fn)
        archive=load('successive_1250' if tag=='aa' else 'cross_1255',fn.replace('-aa.','-clear.'))
        assert (doc['seed'],doc['first'],doc['mode'],doc['start'])==(283000,cue,tag,start)
        for k in ('questions','identity','projection','extra','personalBytes'):
            assert doc[k]==archive[k]
        assert doc['historyBytes']==36 and doc['personalBytes']==131072
        assert len(doc['rows'])==8 and max(doc['keyGap'],doc['reverseGap'])<=1e-6
        for i,example in enumerate(doc['rows'],start):
            assert example['initial']==archive['rows'][i]['initial']
            assert len(example['steps'])==9
            for t,e in enumerate(example['steps'],1):
                live[f'{tag}-283000-{cue}-{i:02}-{t}']=e
    rows={}
    for key,r in sorted(old.items()):
        t=int(key[-1])
        if t==1:
            order=[]
            fork=False
        ref=states[key]
        original=ref['arms']['when']
        slot=r['slot']
        arms={m:dict(**r['arms'][kind],old=original['protected'][6:],active=original['active'])
              for m,kind in [('base','equal'),('fit','mix')]}
        prior=rows[key[:-1]+str(t-1)]['arms']['early']['pred'] if t>1 else [None]*6
        candidate=None
        changed=[]
        if key in live:
            e=live[key]
            assert e['item']==slot and e['receipt']==r['labels'][slot] and e['read']['state']==e['end']
            arms['early']=decode(e['read'],50,params)
            arms['earlyFit']=decode(e['read'],mix,params)
            if t>1:
                d=e['diagnostic']
                candidate=[None]*6
                assert len(order)==len(d['before'])==len(d['candidate'])
                for i,j in enumerate(order):
                    assert top(d['before'][i])==prior[j]
                    candidate[j]=top(d['candidate'][i])
                changed=[j for j in range(6) if j!=slot and candidate[j]!=prior[j]]
                assert bool(changed)==bool(e['protection'])
                if changed:
                    assert set(e['protection'])=={'m2.','m4.'}
                    for x in e['protection'].values():
                        assert x['rank']==min(t,6) and max(x['stay'],x['spill'])<=1e-6
                else:
                    assert d['trial']==e['end']
                    assert all(candidate[j]==arms['early']['pred'][j] for j in order)
                if t<=6 and not fork:
                    assert d['trial']==original['state']
                if t<=6 and changed:
                    fork=True
            else:
                assert not e['diagnostic'] and not e['protection']
            if not fork:
                assert original['state']==e['end']
                assert arms['early']==arms['base'] and arms['earlyFit']==arms['fit']
                if t>=7:
                    assert ref['trigger']==changed and ref['proposal']==candidate
        else:
            assert not fork
            arms['early']=arms['base']
            arms['earlyFit']=arms['fit']
            if t>1 and t<=6:
                candidate=[arms['early']['pred'][j] if j in order else None for j in range(6)]
                assert candidate==prior
            elif t>=7:
                candidate=ref['proposal']
                changed=ref['trigger']
        if t<=6:
            order.append(slot)
        rows[key]=dict(slot=slot,labels=r['labels'],table=r['table'],prior=r['prior'],arms=arms,
                       live=key in live,fork=fork,changed=changed,candidate=candidate)
    assert len(rows)==3456 and len(live)==216
    return rows


def evaluate(r,m):
    values=r['arms'][m]
    slot=r['slot']
    errors=set()
    totals=Counter()
    for j,y in enumerate(r['labels']):
        if y is None:
            continue
        if values['pred'][j]!=y:
            errors.add(f'item{j}')
            totals['last' if j==slot else 'previous']+=1
            totals['forgot']+=int(j in r['prior'])
    for j,g in enumerate(r['table']):
        a=values['targets'][j]
        if a!=g['gold']:
            errors.add(f'target{j}')
            totals['miss' if a is None else g['kind']+'Err']+=1
    for j,y in enumerate(values['old']):
        if y!=j%4:
            totals['old']+=1
            errors.add(f'old{j}')
    for j,on in enumerate(values['active']):
        if on!=(2<=j<8 and r['labels'][j-2] is not None):
            totals['route']+=1
            errors.add(f'route{j}')
    return errors,totals


def score(rows):
    groups=defaultdict(Counter)
    failed=defaultdict(set)
    triggers={}
    changes={}
    counters=Counter()
    for key,r in sorted(rows.items()):
        t=int(key[-1])
        base=evaluate(r,'base')[0]
        for m in MODES:
            bad,v=evaluate(r,m)
            v.update(n=1,fixed=len(base-bad),lost=len(bad-base))
            for g in ('all',key[:2],'live' if r['live'] else 'reused'):
                groups[g+'-'+m].update(v)
                if bad:
                    failed[g+'-'+m].add(key[:-2])
            if bad or base:
                changes.setdefault(key,{})[m]=sorted(bad)
        if t==1:
            continue
        prev=rows[key[:-1]+str(t-1)]['arms']['early']['pred']
        if r['changed']:
            counters['early' if t<=6 else 'late']+=1
            triggers[key]=r['changed']
        counters['newFork']+=int(t<=6 and bool(r['changed']) and not rows[key[:-1]+str(t-1)]['fork'])
        for j,y in enumerate(r['labels']):
            if j==r['slot'] or y is None:
                continue
            a,b,c=prev[j],r['candidate'][j],r['arms']['early']['pred'][j]
            counters['damage']+=int(a==y!=b)
            counters['prevented']+=int(a==y!=b and c==y)
            counters['restored']+=int(a!=y==b)
            counters['blocked']+=int(a!=y==b and c!=y)
            counters['worsened']+=int(b==y!=c)
    for name,v in groups.items():
        v['perfect']=v['n']//9-len(failed[name])
    assert groups['all-base']['perfect']==381 and groups['all-fit']['perfect']==383
    ok=(groups['all-early']['perfect']==384 and groups['all-early']['lost']==0 and counters['blocked']==0)
    return dict(groups={k:dict(v) for k,v in groups.items()},triggers=triggers,
                counts=dict(counters),changes=changes,passes=ok)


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
            with (root/k).open('xb') as f:
                f.write(gzip.compress(data,mtime=0) if k.endswith('.gz') else data)
    print('Checked 3456 steps and both readout mixtures.',doc['passes'])
