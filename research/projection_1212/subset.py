"""Post hoc. Can one multiplier on the old score differences retain all newly won pairs?"""
from fractions import Fraction
from pathlib import Path
import argparse,json
from response import describe,HERE,read


def inspect(root):
    ref=HERE.parent/'gain_1211/results'
    intervals=read(ref/'intervals.json')
    source=describe(root);result={};everything=[]
    def sweep(events):
        hits=peak=0
        for k in sorted(events):
            hits+=events[k];peak=max(peak,hits)
        return peak
    def analyse(items):
        events={};never=[];rows=[]
        for seed,c,key,yes,no in items:
            points={Fraction(0)}
            for v in (yes,no):
                if v:points.update(Fraction(k) for k in (v[0],v[2]) if k is not None)
            def inside(v,x):
                if not v:return False
                lo=Fraction(v[0]);hi=Fraction(v[2]) if v[2] else None
                return (x>lo or (x==lo and v[1])) and (hi is None or x<hi or (x==hi and v[3]))
            xs=sorted(points);prior=0;ever=False
            assert not (inside(yes,1) and not inside(no,1))
            for x,z in zip(xs,xs[1:]+[xs[-1]+2]):
                for side,p in enumerate((x,(x+z)/2)):
                    won=int(inside(yes,p) and not inside(no,p));ever|=bool(won)
                    events[x,side]=events.get((x,side),0)+won-prior
                    prior=won
            rows.append([seed,c,key,yes,no])
            if not ever:never.append([seed,c,key])
        return dict(n=len(items),peak=sweep(events),impossible=never,rows=rows)
    for s in (282000,283000):
        for c in (34,35):
            d={(k,tuple(x)):interval for a,b,k,x,y,interval in intervals if (s,c)==(a,b) and k in ('related','other')}
            assert len(d)==96;items=[]
            for row in source[f'{s}-cue-c{c}']['rows']:
                if not row['active'] or row['before']:continue
                key=row['key'][:2]+row['key'][3:]
                items.append((s,c,key,d['related',key],d['other',key]))
            result[f'{s}-{c}']=analyse(items);everything.extend(items)
    result['all']=analyse(everything)
    # Confirm the subset statement on the full T1211 grid, including ties.
    grid=read(ref/'segments.json')
    mask={}
    for k,items in result.items():
        valid=set(range(len(grid)))
        for seed,c,key,yes,no in items['rows']:
            def positions(v):
                if v is None:return set()
                lo=mask[v[0]]+int(not v[1])
                hi=mask[v[2]]+int(v[3]) if v[2] is not None else len(grid)
                return set(range(lo,hi))
            if not mask:mask.update({r[0]:i for i,r in enumerate(grid) if not r[1]})
            valid.intersection_update(positions(yes)-positions(no))
        assert bool(valid)==(items['peak']==items['n'])
        items['cover']=len(valid)
        items['withOld']=sum(all(row[4]<=51 for row in grid[i][2]) for i in valid)
        if k=='all':
            def dominates(i):
                for row,(s,c) in zip(grid[i][2],[(282000,34),(282000,35),(283000,34),(283000,35)]):
                    n,related,other,same,damage=row
                    actual=source[f'{s}-cue-c{c}']['rows']
                    if n<sum(x['active'] for x in actual) or other>sum(x['other'][1]==x['key'][3] for x in actual) or damage>0:return False
                return True
            items['alsoMatch']=sum(dominates(i) for i in valid)
            items['jointFloor']=min(sum(row[0] for row in grid[i][2]) for i in valid)
            items['jointCeiling']=max(sum(row[0] for row in grid[i][2]) for i in valid)
            items['oldFloor']=min(sum(row[4] for row in grid[i][2]) for i in valid)
            items['repeatFloor']=min(sum(row[2] for row in grid[i][2]) for i in valid)
            items['repeatCeiling']=max(sum(row[2] for row in grid[i][2]) for i in valid)
            items['oldCeiling']=max(sum(row[4] for row in grid[i][2]) for i in valid)
            items['indices']=sorted(valid)
    return result


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path,nargs='?',default=HERE/'results')
    print(json.dumps(inspect(cli.parse_args().root),indent=2,sort_keys=True))
