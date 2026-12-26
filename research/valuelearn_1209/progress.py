"""Post-hoc loss diagnostics on pre-optimizer predictions. Never used for selection."""
import argparse,json,math
from statistics import median
from pathlib import Path
from evaluate import REF,read,answer,SEEDS,METHODS,STORE


def odds(scores,label):
    other=scores[:label]+scores[label+1:];m=max(other)
    return scores[label]-m-math.log(sum(math.exp(x-m) for x in other))


def describe(root):
    summary={}
    for seed in SEEDS:
        for mode in METHODS:
            stages=[]
            for step in (24,48,72,96):
                records=read((REF if mode=='exclude' else root)/f'{seed}-{mode}-s{step}/train.json')['records'];d=[];pos=neg=ties=0
                for r in records:
                    a,b,_=r['rows'];y=a[2];p,q,_=r['prediction'];assert y==b[2]
                    assert a[1]==b[1] and a[0]!=b[0]
                    delta=odds(p,y)-odds(q,y);d.append(delta)
                    i,j=answer(p),answer(q);pos+=i==y!=j;neg+=j==y!=i;ties+=i==j
                stages.append(dict(end=step,higher=sum(x>0 for x in d),margin=sum(x>=1 for x in d),median=median(d),
                                   sameClass=ties,correctPair=pos,reversePair=neg,deltas=d))
            summary[f'{seed}-{mode}']=stages
    return summary


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path,nargs='?',default=STORE)
    print(json.dumps(describe(p.parse_args().root),indent=2,allow_nan=False))
