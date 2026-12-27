"""Independent fit check and reconstruction of the full evaluation."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations_with_replacement
import math
import random
import hashlib
import json
import gzip
import sys

ROOT = Path(__file__).resolve().parent


def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def expected(bank):
    present = {x for x in bank if x is not None}
    if len(present)<3:
        return None
    return (set(range(4))-present).pop()


def count(items):
    freq = Counter(items)
    return [freq[i] for i in range(4)]


def training():
    table = []
    for seed in [282000,283000]:
        for cue in [34,35]:
            path = ROOT.parent/'stream_1248/results'/f'{seed}-c{cue}-clear.json.gz'
            for episode in read(path)['rows']:
                bank = {}
                for step in episode['steps']:
                    bank[step['item']] = step['receipt']
                    view = step['read']
                    for side in ((0,1,2),(3,4,5)):
                        tokens = []
                        for i in side:
                            coverage = view['coverage'][2+i]
                            if sum(coverage)/2<=0.99:
                                continue
                            v = [sum(pair) for pair in zip(*view['score'][2+i],strict=True)]
                            tokens.append(v.index(max(v)))
                        table.append([count(tokens),expected([bank.get(i) for i in side])])
    assert len(table)==1344
    return table


def vector(h,i,d):
    n = h[i]
    rest = h[:i]+h[i+1:]
    if d==3:
        return [1,n,sum(rest)]
    return [1,n,n**2,sum(rest),sum(z**2 for z in rest)]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))


def verify_fit(coef,data):
    # Positive L2 curvature makes any stationary point the unique minimum.
    pieces = [[.01*x] for x in coef]
    for h,y in data:
        for i in range(4):
            f = vector(h,i,len(coef))
            z = dot(coef,f)
            residual = 1/(1+math.exp(-z))-int(i==y)
            for values,coordinate in zip(pieces,f,strict=True):
                values.append(residual*coordinate)
    assert all(abs(math.fsum(v))<1e-7 for v in pieces)


def decide(h,coef):
    raw = [dot(coef,vector(h,j,len(coef))) for j in range(len(h))]
    best = sorted(range(len(raw)),key=lambda i:(-raw[i],i))
    i,j = best[:2]
    if raw[i]<=0:
        return None,False
    return i,raw[i]==raw[j]


def check_sizes(doc):
    for k in (2,3,4,5,6,8):
        for rule in ['absent','repeat'] if k==4 else ['absent']:
            counters = Counter()
            errors = []
            for n in range(k):
                for values in combinations_with_replacement(range(k),n):
                    bins = [values.count(i) for i in range(k)]
                    result,tie = decide(bins,doc['model']['shared'])
                    counts = Counter(values)
                    gold = None
                    if n==k-1:
                        if rule=='absent' and len(counts)==k-1:
                            gold = (set(range(k))-set(counts)).pop()
                        if rule=='repeat' and sorted(counts.values())==[1,2]:
                            gold = counts.most_common(1)[0][0]
                    counters['total']+=1
                    counters['ties']+=tie
                    if gold is not None:
                        counters['required']+=1
                    if gold!=result:
                        errors.append((bins,gold,result))
                        if result is None:
                            counters['miss']+=1
                        elif gold is None:
                            counters['falseAnswer']+=1
                        else:
                            counters['wrong']+=1
            row = doc['counts'][f'{rule}-{k}']
            assert counters==Counter(row['counts']) and counters['total']==math.comb(2*k-1,k)
            if errors:
                h,y,a = min(errors)
                assert row['first']==dict(hist=h,gold=y,answer=a)
            else:
                assert row['first'] is None


def audit(out):
    from readout import predict
    doc = read(out/'score.json')
    params = doc['model']
    assert read(out/'weights.json')==dict(shared=params['shared'],trainingHash=params['trainingHash'])
    data = training()
    assert hashlib.sha256(json.dumps(data).encode()).hexdigest()==params['trainingHash']
    seen = {tuple(h) for h,y in data}
    assert params['seen']==[list(x) for x in sorted(seen)] and params['examples']==len(data)
    assert params['answers']==sum(y is not None for _,y in data)
    verify_fit(params['shared'],data)
    verify_fit(params['linear'],data)
    answers = [y for _,y in data]
    random.Random(125800).shuffle(answers)
    verify_fit(params['shuffle'],[(x[0],y) for x,y in zip(data,answers,strict=True)])
    source = read(ROOT.parent/'trigger_1257/results/decisions.json.gz')
    results = read(out/'decisions.json.gz')
    assert len(source)==3456 and len(results)==20736
    totals = defaultdict(Counter)
    failed = defaultdict(set)
    changes = {}
    for step,r in source.items():
        tag,seed,cue,n,t = step.split('-')
        for arm in ('plain','always','when'):
            v = r['arms'][arm]
            memory = [guess if on else None for on,guess in zip(v['active'][2:8],v['protected'][:6],strict=True)]
            for side in (0,1):
                key = f'{step}-{arm}-{side}'
                start = 3*side
                own = memory[start:start+3]
                other = memory[3-start:6-start]
                truth = r['labels'][start:start+3]
                label = expected(truth)
                kind = 'early' if None in truth else 'conflict' if label is None else 'complete'
                hist = count(own)
                options = dict(explicit=expected(own),original=v['targets'][side]['answer'],ideal=label)
                ties = {}
                for name in ('linear','shuffle','swap','shared'):
                    w = params['shared' if name=='swap' else name]
                    options[name],ties[name] = decide(count(other) if name=='swap' else hist,w)
                portable = predict(own,params['shared'])
                assert (portable['choice'],portable['tied'])==(options['shared'],ties['shared'])
                known = tuple(hist) in seen
                assert results[key]==dict(hist=hist,seen=known,faithful=own==truth,
                                         answers=options,ties=ties,kind=kind,gold=label)
                ref = options['original']
                if (ref==label)!=(options['shared']==label):
                    changes[key]=dict(original=ref,new=options['shared'],gold=label)
                groups = ['all',tag,'seed'+seed,'first'+cue,'step'+t,
                          'faithful' if own==truth else 'misread','seen' if known else 'unseen']
                for m,answer in options.items():
                    delta = Counter(n=1)
                    delta[kind]+=1
                    if ties.get(m,False):
                        delta['ties']+=1
                    if answer==label:
                        delta['correct']+=1
                        if ref!=label:
                            delta['fixed']+=1
                    else:
                        if ref==label:
                            delta['lost']+=1
                        if kind=='complete':
                            delta['miss' if answer is None else 'wrong']+=1
                        else:
                            delta[kind+'Err']+=1
                    for g in groups:
                        name = '-'.join((arm,g,m))
                        totals[name].update(delta)
                        if answer!=label:
                            failed[name].add((tag,seed,cue,n))
    assert set(totals)==set(doc['results']) and changes==doc['changes']
    for k,c in totals.items():
        c['badEpisodes']=len(failed[k])
        assert Counter(doc['results'][k])==c,k
    check_sizes(doc)
    assert doc['transfer']==all(v['first'] is None for k,v in doc['counts'].items() if k!='repeat-4')
    def errors(m,g='all'):
        a=totals['when-'+g+'-'+m]
        return a['n']-a['correct']
    passed=(errors('shared','faithful')==0 and totals['when-all-shared']['lost']==0 and
            errors('shared')<min(errors(m) for m in ('original','linear','shuffle','swap')))
    assert doc['passes']==passed
    print('Checked 1344 examples, three optima, 20736 decisions and cardinality tests.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
