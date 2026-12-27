"""Portable four-class experimental readout. No optimizer or training data required."""
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import sys


def predict(values,weights):
    """Three routed model choices; None denotes an uncovered input."""
    if len(values)!=3 or any(v is not None and (type(v) is not int or not 0<=v<4) for v in values):
        raise ValueError('expected three choices in 0..3 or null')
    if len(weights)!=5 or not all(isfinite(x) for x in weights):
        raise ValueError('expected five finite parameters')
    counts = Counter(values)
    scores = []
    for i in range(4):
        n = counts[i]
        other = [counts[j] for j in range(4) if j!=i]
        terms = (1,n,n*n,sum(other),sum(a*a for a in other))
        scores.append(sum(a*b for a,b in zip(terms,weights,strict=True)))
    best = max(scores)
    return dict(choice=scores.index(best) if best>0 else None,
                tied=best>0 and scores.count(best)>1,logits=scores)


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit("Pass a single JSON array of three choices, for example [0,2,null]")
    path = Path(__file__).resolve().parent/'results'/'weights.json'
    weights = json.loads(path.read_bytes())['shared']
    print(json.dumps(predict(json.loads(sys.argv[1]),weights),allow_nan=False))
