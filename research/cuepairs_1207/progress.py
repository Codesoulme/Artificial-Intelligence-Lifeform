"""Post-hoc loss diagnostics on pre-optimizer predictions. Never used for selection."""
import argparse,json,math
from statistics import median
from pathlib import Path
from evaluate import read,answer,SEEDS,METHODS,STORE


def odds(scores,label):
    other=scores[:label]+scores[label+1:];m=max(other)
    return scores[label]-m-math.log(sum(math.exp(x-m) for x in other))


def describe(root):
    summary={}
    for seed in SEEDS:
        for mode in METHODS:
            stages=[]
            for step in (24,48,72,96):
                records=read(root/f'{seed}-{mode}-s{step}/train.json')['records'];d=[];pos=neg=ties=0
                for r in records:
                    a,b,_=r['rows'];y=a[2];p,q,_=r['prediction'];assert y==b[2]
                    if mode!='ordinary':assert a[0][:2]==b[0][:2] and a[1][:2]==b[1][:2] and a[0][2]+b[0][2]==69
                    delta=odds(p,y)-odds(q,y);d.append(delta)
                    i,j=answer(p),answer(q);pos+=i==y!=j;neg+=j==y!=i;ties+=i==j
                    if mode=='rank':
                        extra=math.log1p(math.exp(1-delta))/3
                        assert -1e-5<=extra<=r['detail']['task']+1e-5
                stages.append(dict(end=step,higher=sum(x>0 for x in d),margin=sum(x>=1 for x in d),median=median(d),
                                   sameClass=ties,correctPair=pos,reversePair=neg,deltas=d))
            summary[f'{seed}-{mode}']=stages
    return summary


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path,nargs='?',default=STORE)
    print(json.dumps(describe(p.parse_args().root),indent=2,allow_nan=False))
