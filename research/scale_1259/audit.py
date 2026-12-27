"""Reconstruct training and all test cases without importing score or readout."""
from collections import Counter, defaultdict
from pathlib import Path
from itertools import combinations_with_replacement
import math
import gzip
import json
import sys

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'learned_1258/results'


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def samples(k):
    for n in range(k):
        for seq in combinations_with_replacement(range(k),n):
            yield [seq.count(i) for i in range(k)]


def answer(h):
    seen=[i for i,n in enumerate(h) if n]
    if len(seen)!=len(h)-1:
        return None
    return (set(range(len(h)))-set(seen)).pop()


def point(h,i,dim,size=None):
    others=h[:i]+h[i+1:]
    f=[1,h[i],h[i]**2,sum(others),sum(v**2 for v in others)]
    if dim==6:
        f.append(len(h) if size is None else size)
    return f


def dot(w,x):
    return sum(a*b for a,b in zip(w,x,strict=True))


def optimum(w):
    summands=[[.01*a] for a in w]
    for k in (3,5):
        for h in samples(k):
            for j in range(k):
                v=point(h,j,len(w))
                diff=1/(1+math.exp(-dot(w,v)))-int(j==answer(h))
                for terms,x in zip(summands,v,strict=True):
                    terms.append(diff*x)
    assert all(len(v)==661 and abs(math.fsum(v))<1e-7 for v in summands)


def generate():
    for k in range(2,9):
        for h in samples(k):
            yield h,'all'
    for k in (9,12,16,32,64):
        for offset in range(k):
            for prefix,label in [([0,1,1],'full'),([0,0,1],'short'),([0,0,2],'repeat')]:
                h=prefix+[1]*(k-3)
                yield h[-offset:]+h[:-offset],label


def audit(out):
    w=read(out/'weights.json')
    raw=read(out/'decisions.json.gz')
    doc=read(out/'score.json')
    assert doc['model']==w
    assert w['frozen']==read(PREV/'weights.json')['shared']
    for m in ('size','blind'):
        optimum(w[m])
    methods=['size','blind','four','frozen','tie','explicit']
    checked=set()
    totals=defaultdict(Counter)
    examples={}
    for h,kind in generate():
        k=len(h)
        key=''.join(str(i) for i in h)
        assert key not in checked
        checked.add(key)
        observed=raw['tests'][key]
        gold=answer(h)
        assert observed['group']==kind and observed['gold']==gold
        assert set(observed['answers'])==set(methods)
        tied=[]
        for m in methods:
            if m=='explicit':
                pick=gold
            else:
                coef=w[{'four':'size','tie':'frozen'}.get(m,m)]
                logits=[dot(coef,point(h,i,len(coef),4 if m=='four' else None)) for i in range(k)]
                a,b=sorted(range(k),key=lambda i:-logits[i])[:2]
                pick=a if logits[a]>0 else None
                if pick is not None and logits[a]==logits[b]:
                    tied.append(m)
                    if m=='tie':
                        pick=None
            assert pick==observed['answers'][m]
            splits=[str(k),kind,'stress' if k>8 else 'train' if k in [3,5] else 'held']
            for g in splits:
                c=totals[m,g]
                c['n']+=1
                c['required']+=int(gold is not None)
                c['ties']+=int(m in tied)
                if pick!=gold:
                    c['errors']+=1
                    c['tiedErrors']+=int(m in tied)
                    c['miss' if pick is None else 'falseAnswer' if gold is None else 'wrong']+=1
                    examples[m,g]=min(key,examples.get((m,g),key))
        assert tied==observed['ties']
    assert set(raw['tests'])==checked
    assert len(checked)==sum(math.comb(2*k-1,k) for k in range(2,9))+3*133
    for (m,g),c in totals.items():
        report=doc['groups'][m]
        assert c==Counter(report['counts'][g])
        assert examples.get((m,g))==report['first'].get(g)
    for m in methods:
        for k in range(2,8):
            both=0
            for key,r in raw['tests'].items():
                if len(key)==k and r['gold'] is not None and r['answers'][m]==r['gold']:
                    both+=int(raw['tests'][key+'0']['answers'][m] is None)
            assert doc['pairs'][m][str(k)]==both
    scores=defaultdict(Counter)
    count=0
    for key,r in read(PREV/'decisions.json.gz').items():
        if key.split('-')[-2]!='when':
            continue
        count+=1
        ref=''.join(map(str,r['hist']))
        assert raw['observed'][key]==dict(ref=ref,gold=r['gold'])
        old=r['answers']['shared']==r['gold']
        for m in methods:
            ok=raw['tests'][ref]['answers'][m]==r['gold']
            scores[m]['correct']+=int(ok)
            scores[m]['fixed']+=int(ok and not old)
            scores[m]['lost']+=int(old and not ok)
    assert count==len(raw['observed'])==6912
    for m,c in scores.items():
        assert Counter(doc['actual'][m])==c
    passed=(not totals['size','held']['errors'] and all(int(k)==n for k,n in doc['pairs']['size'].items())
            and not scores['size']['lost'] and all(totals[m,'held']['errors'] for m in ('blind','tie')))
    assert passed==doc['passes']
    print('Reconstructed both optima,',len(checked),'cases and all old queries.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
