"""Shared readout for observed class counts. The caller supplies the candidate set."""
import json
import math
from pathlib import Path
import sys


def features(h,i,k):
    n = h[i]
    row = (1,n,n*n,sum(h)-n,sum(x*x for x in h)-n*n)
    return row if k is None else row+(k,)


def decide(h,w,force=None,abstain_tie=False):
    if not 2<=len(h)<=64 or any(type(x) is not int or x<0 for x in h) or sum(h)>=len(h):
        raise ValueError('expected 2 to 64 nonnegative integer counts with sum below class count')
    if len(w) not in (5,6) or not all(math.isfinite(x) for x in w):
        raise ValueError('invalid weights')
    k = (len(h) if force is None else force) if len(w)==6 else None
    scores = [sum(x*y for x,y in zip(features(h,i,k),w,strict=True)) for i in range(len(h))]
    top = max(scores)
    tied = top>0 and scores.count(top)>1
    return (None if top<=0 or (tied and abstain_tie) else scores.index(top)),tied


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Pass counts such as [0,1,1,1]')
    w=json.loads((Path(__file__).parent/'results/weights.json').read_bytes())['size']
    answer,tied=decide(json.loads(sys.argv[1]),w)
    print(json.dumps(dict(answer=answer,tied=tied)))
