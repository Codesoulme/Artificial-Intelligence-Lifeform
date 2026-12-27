"""Learn a shared decision function from older SPORA trajectories."""
from collections import Counter
from itertools import product
from pathlib import Path
import gzip
import hashlib
import json
import random
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = 'stream_1248'
TEST = 'trigger_1257'
MODES = ('shared','linear','shuffle','swap','original','explicit','ideal')
ARMS = ('plain','always','when')
GROUPS = ('aa','ab','ba','bb')


def read(p):
    data = p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix=='.gz' else data)


def digest(p):
    data = p.read_bytes()
    return hashlib.sha256(data if p.suffix=='.gz' else data.replace(b'\r\n',b'\n')).hexdigest()


def load(folder,filename):
    root = HERE.parent/folder/'results'
    assert digest(root/filename)==read(root/'records.json')[filename]
    return read(root/filename)


def support(values):
    return tuple(values.count(i) for i in range(4))


def target(values):
    if None in values or len(set(values))<3:
        return None
    return 6-sum(values)


def demonstrations():
    data = []
    for seed,cue in product((282000,283000),(34,35)):
        raw = load(TRAIN,f'{seed}-c{cue}-clear.json.gz')
        assert (raw['seed'],raw['first'],raw['mode'])==(seed,cue,'clear')
        assert len(raw['rows'])==24
        for case in raw['rows']:
            memory = [None]*6
            assert len(case['steps'])==7
            for e in case['steps']:
                memory[e['item']] = e['receipt']
                info = e['read']
                for start in (0,3):
                    values = []
                    for i in range(start+2,start+5):
                        if sum(info['coverage'][i])>1.98:
                            a,b = info['score'][i]
                            values.append(max(range(4),key=lambda k:a[k]+b[k]))
                    data.append((support(values),target(memory[start:start+3])))
    assert len(data)==1344
    return data


def features(hist,i,linear):
    n = hist[i]
    others = sum(hist)-n
    if linear:
        return 1,n,others
    return 1,n,n*n,others,sum(x*x for x in hist)-n*n


def fit(data,linear=False):
    X = np.asarray([features(hist,j,linear) for hist,_ in data for j in range(4)],dtype=float)
    y = np.asarray([int(label==j) for _,label in data for j in range(4)],dtype=float)
    coef = np.zeros(X.shape[1])
    for step in range(32):
        p = 1/(1+np.exp(-(X@coef)))
        gradient = X.T@(p-y)+0.01*coef
        hessian = X.T@((p*(1-p))[:,None]*X)+0.01*np.eye(len(coef))
        coef -= np.linalg.solve(hessian,gradient)
    assert np.isfinite(coef).all() and np.max(np.abs(gradient))<1e-7
    return coef.tolist()


def train():
    data = demonstrations()
    labels = [label for _,label in data]
    random.Random(125800).shuffle(labels)
    shuffled = [(hist,labels[i]) for i,(hist,_) in enumerate(data)]
    return dict(shared=fit(data),linear=fit(data,True),shuffle=fit(shuffled),
                trainingHash=hashlib.sha256(json.dumps(data).encode()).hexdigest(),
                seen=sorted(set(hist for hist,_ in data)),examples=len(data),
                answers=sum(y is not None for _,y in data))


def decide(hist,w):
    scores = [sum(x*y for x,y in zip(features(hist,i,len(w)==3),w,strict=True))
              for i in range(len(hist))]
    peak = max(scores)
    return (scores.index(peak) if peak>0 else None,peak>0 and scores.count(peak)>1)


def current(active,pred,start):
    return [pred[i] if active[2+i] else None for i in range(start,start+3)]


def infer(mem,other,model):
    hist = support(mem)
    answers = {}
    ties = {}
    for method in ('shared','linear','shuffle','swap'):
        weights = model['shared' if method=='swap' else method]
        answers[method],ties[method] = decide(support(other) if method=='swap' else hist,weights)
    answers['explicit'] = target(mem)
    return answers,ties,hist


def replay(model):
    prior = load(TEST,'decisions.json.gz')
    assert len(prior)==3456
    rows = {}
    for key,r in sorted(prior.items()):
        for arm in ARMS:
            state = r['arms'][arm]
            both = [current(state['active'],state['protected'],s) for s in (0,3)]
            for side,mem in enumerate(both):
                answers,ties,hist = infer(mem,both[1-side],model)
                answers['original'] = state['targets'][side]['answer']
                truth = r['labels'][side*3:side*3+3]
                gold = target(truth)
                assert gold==r['table'][side]['gold']
                answers['ideal'] = gold
                rows[f'{key}-{arm}-{side}'] = dict(answers=answers,ties=ties,hist=list(hist),
                    seen=hist in model['seen'],faithful=mem==truth,kind=r['table'][side]['kind'],gold=gold)
    assert len(rows)==20736
    return rows


def vectors(k,left):
    if k==1:
        for i in range(left+1):
            yield (i,)
    else:
        for i in range(left+1):
            for tail in vectors(k-1,left-i):
                yield (i,)+tail


def enumerate_counts(model):
    report = {}
    for k in (2,3,4,5,6,8):
        for task in (('absent','repeat') if k==4 else ('absent',)):
            stats = Counter()
            first = None
            for hist in vectors(k,k-1):
                gold = None
                if sum(hist)==k-1:
                    if task=='absent' and hist.count(0)==1:
                        gold = hist.index(0)
                    if task=='repeat' and hist.count(2)==1:
                        gold = hist.index(2)
                result,tie = decide(hist,model['shared'])
                stats['total']+=1
                stats['ties']+=int(tie)
                stats['required']+=int(gold is not None)
                if result!=gold:
                    stats['falseAnswer' if gold is None else 'miss' if result is None else 'wrong']+=1
                    if first is None:
                        first = dict(hist=list(hist),gold=gold,answer=result)
            report[f'{task}-{k}'] = dict(counts=dict(stats),first=first)
    return report


def score(model,rows):
    totals = {}
    bad = {}
    diff = {}
    for key,r in rows.items():
        tag,seed,cue,n,t,arm,side = key.split('-')
        episode = '-'.join((tag,seed,cue,n))
        original = r['answers']['original']==r['gold']
        if original != (r['answers']['shared']==r['gold']):
            diff[key] = dict(original=r['answers']['original'],new=r['answers']['shared'],gold=r['gold'])
        for m in MODES:
            answer = r['answers'][m]
            ok = answer==r['gold']
            for group in ('all',tag,'seed'+seed,'first'+cue,'step'+t,'faithful' if r['faithful'] else 'misread',
                          'seen' if r['seen'] else 'unseen'):
                name = f'{arm}-{group}-{m}'
                a = totals.setdefault(name,Counter())
                failures = bad.setdefault(name,set())
                a['n']+=1
                a[r['kind']]+=1
                a['correct']+=int(ok)
                a['ties']+=int(r['ties'].get(m,False))
                a['fixed']+=int(ok and not original)
                a['lost']+=int(original and not ok)
                if not ok:
                    failures.add(episode)
                    if r['kind']=='complete':
                        a['miss' if answer is None else 'wrong']+=1
                    else:
                        a[r['kind']+'Err']+=1
    for name,v in totals.items():
        v['badEpisodes']=len(bad[name])
    primary = totals['when-all-shared']
    assert primary['n']==6912
    accurate = totals['when-faithful-shared']
    passes = (primary['fixed']>0 and primary['lost']==0 and accurate['correct']==accurate['n']
              and all(primary['correct']>totals['when-all-'+m]['correct'] for m in ('linear','shuffle','swap')))
    counts = enumerate_counts(model)
    transfer = all(v['first'] is None for k,v in counts.items() if k.startswith('absent'))
    params = dict(model,seen=[list(v) for v in model['seen']])
    return dict(model=params,results={k:dict(v) for k,v in totals.items()},
                changes=diff,counts=counts,passes=passes,transfer=transfer)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start = time.perf_counter_ns()
    fitted = train()
    before = time.perf_counter_ns()
    weights = dict(shared=fitted['shared'],trainingHash=fitted['trainingHash'])
    if len(sys.argv)>1:
        root = Path(sys.argv[1])
        root.mkdir(exist_ok=True)
        with (root/'weights.json').open('xb') as f:
            f.write((json.dumps(weights,sort_keys=True,indent=2)+'\n').encode())
    print('Frozen',fitted['trainingHash'],fitted['shared'],flush=True)
    rows = replay(fitted)
    doc = score(fitted,rows)
    timing = dict(training=before-start,total=time.perf_counter_ns()-start)
    if len(sys.argv)==1:
        root = HERE/'results'
        assert read(root/'weights.json')==weights
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root = Path(sys.argv[1])
        root.mkdir(exist_ok=True)
        for filename,obj in [('decisions.json.gz',rows),('score.json',doc),('timing.json',timing)]:
            raw = (json.dumps(obj,sort_keys=True,indent=2)+'\n').encode()
            with (root/filename).open('xb') as f:
                f.write(gzip.compress(raw,mtime=0) if filename.endswith('.gz') else raw)
    print('Verified learned readout',doc['passes'],doc['transfer'])
