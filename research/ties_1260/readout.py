"""Exact inference for T1259's stored binary coefficients with a tie abstention."""
import json
from pathlib import Path
import sys


def convert(weights):
    pairs=[x.as_integer_ratio() for x in weights]
    denom=max(b for _,b in pairs)
    assert len(pairs)==6 and all(denom%b==0 for _,b in pairs)
    return dict(denominator=denom,numerators=[a*(denom//b) for a,b in pairs])


def predict(counts,params):
    k=len(counts)
    if not 2<=k<=64 or any(type(n) is not int or n<0 for n in counts) or sum(counts)>=k:
        raise ValueError('Expected 2 to 64 nonnegative integer counts with sum below class count')
    a,b,c,d,e,f=params['numerators']
    total=sum(counts)
    squares=sum(x*x for x in counts)
    scores=[a+b*n+c*n*n+d*(total-n)+e*(squares-n*n)+f*k for n in counts]
    high=max(scores)
    best=scores.index(high) if high>0 else None
    tie=high>0 and scores.count(high)>1
    return dict(answer=None if tie else best,first=best,tie=tie)


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Pass a JSON array of class counts')
    params=json.loads((Path(__file__).parent/'results/weights.json').read_bytes())
    print(json.dumps(predict(json.loads(sys.argv[1]),params)))
