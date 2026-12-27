"""T1259. Is the number of possible outcomes needed for extrapolation?"""
from pathlib import Path
from collections import Counter
import gzip
import hashlib
import json
import sys
import time
import numpy as np
from readout import features, decide

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/'learned_1258/results'
METHODS=('size','blind','four','frozen','tie','explicit')


def read(p):
    data=p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix=='.gz' else data)


def digest(p):
    buf=p.read_bytes()
    return hashlib.sha256(buf if p.suffix=='.gz' else buf.replace(b'\r\n',b'\n')).hexdigest()


def previous(name):
    assert digest(PRIOR/name)==read(PRIOR/'records.json')[name]
    return read(PRIOR/name)


def vectors(k,left):
    if k==1:
        for i in range(left+1):
            yield (i,)
    else:
        for i in range(left+1):
            for tail in vectors(k-1,left-i):
                yield (i,)+tail


def target(h):
    return h.index(0) if h.count(1)==len(h)-1 and 0 in h else None


def fit(size):
    rows=[]
    labels=[]
    for k in (3,5):
        for h in vectors(k,k-1):
            for i in range(k):
                rows.append(features(h,i,k if size else None))
                labels.append(int(i==target(h)))
    assert len(rows)==660
    X=np.asarray(rows,dtype=float)
    y=np.asarray(labels,dtype=float)
    w=np.zeros(X.shape[1])
    for _ in range(32):
        p=1/(1+np.exp(-(X@w)))
        grad=X.T@(p-y)+.01*w
        curvature=X.T@((p*(1-p))[:,None]*X)+.01*np.eye(len(w))
        w-=np.linalg.solve(curvature,grad)
    assert np.isfinite(w).all() and np.max(np.abs(grad))<1e-7
    return w.tolist()


def train():
    return dict(size=fit(True),blind=fit(False),frozen=previous('weights.json')['shared'])


def predict(h,w):
    base=decide(h,w['frozen'])
    missing=[i for i,x in enumerate(h) if x==0]
    return dict(size=decide(h,w['size']),blind=decide(h,w['blind']),four=decide(h,w['size'],4),
                frozen=base,tie=decide(h,w['frozen'],abstain_tie=True),
                explicit=(missing[0] if len(missing)==1 else None,False))


def cases():
    for k in range(2,9):
        for h in vectors(k,k-1):
            yield 'all',h
    for k in (9,12,16,32,64):
        for i in range(k):
            h=[1]*k
            h[i]=0
            yield 'full',tuple(h)
            h[(i+1)%k]=0
            yield 'short',tuple(h)
            h[(i+2)%k]=2
            yield 'repeat',tuple(h)


def name(h):
    return ''.join(map(str,h))


def replay(w):
    tests={}
    for group,h in cases():
        choices=predict(h,w)
        answers={m:p[0] for m,p in choices.items()}
        ties=[m for m,p in choices.items() if p[1]]
        key=name(h)
        assert key not in tests
        tests[key]=dict(group=group,gold=target(h),answers=answers,ties=ties)
    observed={}
    for key,row in previous('decisions.json.gz').items():
        if '-when-' not in key:
            continue
        ref=name(row['hist'])
        assert tests[ref]['answers']['frozen']==row['answers']['shared']
        observed[key]=dict(ref=ref,gold=row['gold'])
    assert len(observed)==6912
    return dict(tests=tests,observed=observed)


def score(w,rows):
    groups={}
    pairs={}
    actual={}
    for m in METHODS:
        counts={}
        first={}
        for key,r in sorted(rows['tests'].items()):
            k=len(key)
            partition=('train' if k in (3,5) else 'held') if k<=8 else 'stress'
            for group in (str(k),partition,r['group'] if k>8 else 'all'):
                a=counts.setdefault(group,Counter())
                result=r['answers'][m]
                a['n']+=1
                a['ties']+=int(m in r['ties'])
                a['required']+=int(r['gold'] is not None)
                if r['gold']!=result:
                    a['errors']+=1
                    a['falseAnswer' if r['gold'] is None else 'miss' if result is None else 'wrong']+=1
                    a['tiedErrors']+=int(m in r['ties'])
                    first.setdefault(group,key)
        groups[m]=dict(counts={g:dict(c) for g,c in counts.items()},first=first)
        paired=Counter()
        for k in range(2,8):
            for i in range(k):
                key='1'*i+'0'+'1'*(k-i-1)
                a,b=[rows['tests'][s]['answers'][m] for s in (key,key+'0')]
                paired[str(k)]+=int(a==i and b is None)
        pairs[m]=dict(paired)
        metrics=Counter()
        for r in rows['observed'].values():
            ans=rows['tests'][r['ref']]['answers']
            ok=ans[m]==r['gold']
            old=ans['frozen']==r['gold']
            metrics.update(correct=int(ok),fixed=int(ok and not old),lost=int(old and not ok))
        actual[m]=dict(metrics)
    errors=lambda m:groups[m]['counts']['held'].get('errors',0)
    passes=(errors('size')==0 and sum(pairs['size'].values())==27 and actual['size']['lost']==0
            and min(errors('blind'),errors('tie'))>0)
    return dict(model=w,groups=groups,pairs=pairs,actual=actual,passes=passes)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    w=train()
    saved=time.perf_counter_ns()
    if len(sys.argv)>1:
        out=Path(sys.argv[1])
        out.mkdir(exist_ok=True)
        with (out/'weights.json').open('xb') as f:
            f.write((json.dumps(w,sort_keys=True,indent=2)+'\n').encode())
    rows=replay(w)
    doc=score(w,rows)
    timing=dict(train=saved-start,total=time.perf_counter_ns()-start)
    if len(sys.argv)==1:
        out=HERE/'results'
        assert read(out/'weights.json')==w and read(out/'decisions.json.gz')==rows and read(out/'score.json')==doc
        assert all(digest(out/k)==v for k,v in read(out/'records.json').items())
    else:
        for k,z in [('score.json',doc),('decisions.json.gz',rows),('timing.json',timing)]:
            data=(json.dumps(z,sort_keys=True,indent=2)+'\n').encode()
            with (out/k).open('xb') as f:
                f.write(gzip.compress(data,mtime=0) if k.endswith('.gz') else data)
    print('Verified',len(rows['tests']),'histograms and 6912 paired queries',doc['passes'])
