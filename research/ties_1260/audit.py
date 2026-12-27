"""Verify observed decisions separately and recompute bounds with rational numbers."""
from fractions import Fraction as Q
from collections import Counter
from pathlib import Path
import gzip
import json
import sys

ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'scale_1259/results'


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def check_bounds(model,cert,den):
    a,b,c,d,e,f=map(Q,model)
    assert d+e>0 and e<0
    first=None
    for k in range(2,257):
        zero=a+f*k+(k-1)*d+(k-1)*e
        assert zero>0
        gaps=[]
        limits=[]
        for n in range(1,k):
            left=k-1-n
            candidate=a+b*n+c*n*n+d*left+e*left+f*k
            missing=a+d*(left+n)+e*(left+n*n)+f*k
            diff=missing-candidate
            assert diff!=0
            if diff>0:
                gaps.append(diff*den)
            else:
                assert n>1
                limits.append(candidate*den)
                if candidate>0 and first is None:
                    counts=[n]+[1]*left+[0]*n
                    values=[]
                    for j,x in enumerate(counts):
                        other=counts[:j]+counts[j+1:]
                        values.append(a+b*x+c*x*x+d*sum(other)+e*sum(v*v for v in other)+f*k)
                    assert values[0]>max(values[1:]) and values[0]==candidate and counts.count(0)>1
                    first=dict(k=k,n=n,score=candidate*den,zeroScore=missing*den,lead=-diff*den)
        z=cert['byK'][str(k)]
        assert z==dict(full=zero*den,minGap=min(gaps),maxCap=max(limits,default=None),
                       byGap=len(gaps),byCap=len(limits),valid=not any(x>0 for x in limits))
    assert first==cert['first']


def verify(h,w):
    total=sum(h)
    squares=sum(z*z for z in h)
    vals=[]
    for n in h:
        row=[1,n,n**2,total-n,squares-n**2,len(h)]
        vals.append(sum(a*b for a,b in zip(row,w,strict=True)))
    ranked=sorted(range(len(h)),key=lambda j:(-vals[j],j))
    a,b=ranked[:2]
    if vals[a]<=0:
        return None,None
    return a,a if vals[a]>vals[b] else None


def audit(out):
    weights=read(out/'weights.json')
    w=read(PREV/'weights.json')['size']
    d=weights['denominator']
    numerators=weights['numerators']
    assert [Q(x,d) for x in numerators]==list(map(Q,w))
    doc=read(out/'score.json')
    check_bounds(w,doc['certificate'],d)
    previous=read(PREV/'decisions.json.gz')
    raw=read(out/'decisions.json.gz')
    assert raw['observed']==previous['observed'] and len(raw['observed'])==6912
    tests=raw['tests']
    assert len(tests)==len(previous['tests'])+4032
    def examples():
        for key,r in previous['tests'].items():
            yield key,list(map(int,key)),'prior' if r['group']=='all' else 'stress'
        for k in range(2,65):
            for n in range(k-1,0,-1):
                other=[int(i<k-1-n) for i in range(k-1)]
                yield f'{k}-{n}-last',other+[n],'last'
                yield f'{k}-{n}-first',[n]+other,'first'
    for key,h,group in examples():
        a,b=verify(h,w)
        c,e=verify(h,numerators)
        gold=h.index(0) if sum(h)==len(h)-1 and max(h)==1 else None
        assert tests[key]==dict(group=group,gold=gold,answers=dict(original=a,floatTie=b,exact=c,exactTie=e))
        if key in previous['tests']:
            assert a==previous['tests'][key]['answers']['size']
    good=all(v['valid'] for k,v in doc['certificate']['byK'].items() if int(k)<=64)
    for name,stats in doc['groups'].items():
        if name=='observed':
            batch=[(tests[r['ref']]['answers'],r['gold']) for r in raw['observed'].values()]
        else:
            batch=[(r['answers'],r['gold']) for r in tests.values() if r['group']==name]
        assert stats['n']==len(batch)
        assert stats['required']==sum(y is not None for _,y in batch)
        baseline={i for i,(a,y) in enumerate(batch) if a['original']!=y}
        for m in ('original','floatTie','exact','exactTie'):
            bad={i for i,(a,y) in enumerate(batch) if a[m]!=y}
            c=Counter(fixed=len(baseline-bad),lost=len(bad-baseline))
            for i in bad:
                a,y=batch[i]
                c['miss' if a[m] is None else 'falseAnswer' if y is None else 'wrong']+=1
            assert c==Counter(stats[m])
            if m=='exactTie' and (bad-baseline or (name!='observed' and bad)):
                good=False
        for x,y,key in [('original','exact','changed'),('floatTie','exactTie','changedTie')]:
            assert stats[key]==sum(a[x]!=a[y] for a,_ in batch)
            if stats[key]:
                good=False
    assert doc['passes']==good
    print('Rational bounds, witness and 20130 replayed decisions checked.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
