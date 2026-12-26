"""T1204. Score paired interventions without importing or executing the network."""
import argparse
from itertools import product
from pathlib import Path
from statistics import median,fmean
import gzip,json,math

HERE=Path(__file__).resolve().parent
DATA=HERE/'results'
PREV=HERE.parent/'exclusion_1203/results'
KEYS=tuple(a+b for a,b in product('0RU',repeat=2))


def read(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)


def top(v):
    assert len(v)==4 and all(map(math.isfinite,v))
    return v.index(max(v))


def val(v,y):return v[y]-fmean(x for k,x in enumerate(v) if k!=y)


def effects(r):
    y=r['receipt'];m={k:val(v,y) for k,v in r['scores'].items()}
    d=m['RR']-m['UU'];m2=(m['RR']-m['UR']+m['RU']-m['UU'])/2
    m4=(m['RR']-m['RU']+m['UR']-m['UU'])/2
    assert abs(d-m2-m4)<1e-10
    return dict(total=d,second=m2,fourth=m4,secondOnly=m['R0']-m['U0'],fourthOnly=m['0R']-m['0U'],
                interaction=m['RR']-m['RU']-m['UR']+m['UU'],related=m['RR']-m['00'],other=m['UU']-m['00'])


def stats(xs,tol=.0004):
    return dict(median=median(xs),absMedian=median(map(abs,xs)),positive=sum(x>tol for x in xs),
                negative=sum(x< -tol for x in xs),near=sum(abs(x)<=tol for x in xs))


def summary(rows):
    n=len(rows);assert n in (16,48)
    layers={};e=[effects(r) for r in rows]
    terms={k:stats([v[k] for v in e],.0008 if k=='interaction' else .0004) for k in e[0]}
    for layer,pair in [('2','second'),('4','fourth')]:
        measurements=[r['layers'][layer] for r in rows];dist=[v['content'] for v in measurements]
        rec=[fmean(a+b) for a,b in [v['receipt'] for v in measurements]]
        ratio=[x/y for x,y in zip(dist,rec) if y>0];med=median(ratio) if ratio else None
        count=sum(x>1e-6 for x in dist);u=terms[pair]
        layers[layer]=dict(distance=median(dist),receipt=median(rec),nonzero=count,valid=len(ratio),ratio=med,
            written=median([w for v in measurements for w in v['written']]),
            content=len(ratio)==n and count>=.9*n and med>=.10,
            directional=u['positive']>=.75*n and u['median']>=.01)
    answers={}
    for name,a,b in [('both','RR','UU'),('second','R0','U0'),('fourth','0R','0U'),('off','00','00'),('mixed','RU','UR')]:
        output=[(top(r['scores'][a]),top(r['scores'][b]),r['receipt']) for r in rows]
        answers[name]=dict(joint=sum(x==y and z!=y for x,z,y in output),different=sum(x!=z for x,z,y in output),
                           related=sum(x==y for x,z,y in output),repeat=sum(z==y for x,z,y in output))
    shift=median([abs(v[k]) for v in e for k in ('related','other')])
    return dict(n=n,layers=layers,terms=terms,answers=answers,shift=shift,
                common=shift>=.01 and terms['total']['absMedian']<.1*shift)


def evaluate(root=DATA):
    previous={r['seed']:r for r in read(PREV/'score.json')};report={}
    for seed,method,cue in product((282000,283000),('full','exclude'),(34,35)):
        key=f'{seed}-{method}-c{cue}';archive=read(PREV/key/'trace.json.gz');ref=previous[seed]['results'][str(cue)][method]
        original={(tuple(v['question']),v['receipt']):v for p in archive['batches'] for v in p['rows']}
        rows={};errors=[];swap=[]
        for part in (0,4):
            block=read(root/f'{key}-p{part}'/'layers.json.gz')
            assert block['key']==key and block['start']==part and len(block['rows'])==32 and block['shared']==archive['shared']
            assert len(block['errors'])==2;errors.extend(block['errors'])
            for r in block['rows']:
                q=r['query'];y=r['receipt'];idx=tuple(q),y
                assert idx not in rows and set(r['scores'])==set(r['states'])==set(KEYS)
                for k in KEYS:
                    top(r['scores'][k]);assert len(r['states'][k])==64
                assert len(r['swap'])==2;swap.extend(r['swap'])
                for s,k in zip(r['supports'],('RR','UU'),strict=True):
                    old=original[tuple(s),y];ix=old['queries'].index(q)
                    assert r['states'][k]==old['updated'] and r['states']['00']==old['initial']
                    for state,phase in ((k,'after'),('00','frozen')):
                        a,b=r['scores'][state],old[phase][ix];assert top(a)==top(b)
                        assert max(abs(x-z) for x,z in zip(a,b))<=max(block['errors'])
                for layer in ('2','4'):
                    v=r['layers'][layer];assert len(v['written'])==len(v['receipt'])==2
                    for a in v['receipt']:assert len(a)==3
                    assert all(math.isfinite(x) and x>=0 for x in [v['content'],*v['written'],*v['receipt'][0],*v['receipt'][1]])
                rows[idx]=r
        assert len(rows)==64 and 0<=min(errors+swap)<=max(errors+swap)<=1e-4
        groups={'held':[],'trained':[]}
        for old in ref['cases']:
            r=rows[tuple(old['query']),old['receipt']];assert r['supports']==old['supports']
            for k,f in [('RR','related'),('UU','other'),('00','frozen')]:assert top(r['scores'][k])==old[f]
            groups['held' if old['held'] else 'trained'].append(r)
        assert len(groups['held'])==48 and len(groups['trained'])==16
        report[key]=dict(shared=archive['shared'],maxDiff=max(errors),swap=max(swap),**{g:summary(v) for g,v in groups.items()})
    return report


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    args=argparse.ArgumentParser(description=__doc__);args.add_argument('root',type=Path,default=DATA,nargs='?')
    print(json.dumps(evaluate(args.parse_args().root),indent=2,allow_nan=False))
