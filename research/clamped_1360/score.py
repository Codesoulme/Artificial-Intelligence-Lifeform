"""Separate conditional confidence from observed outcomes and the cost of abstention."""
from pathlib import Path
import sys
import time
from train import ROOT,read,save,digest,SEEDS,SOURCES,ARMS,MAIN,PROBS


def action(x,cut=750000):
    return 1 if x>=cut else 0 if x<=1000000-cut else -1


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for s in map(str,SEEDS):
        for key,r in read(root/(s+'.json.gz')).items():
            joint=r['forecasts']['joint']
            truth=r['truth']
            known=[x in (0,1000000) for x in joint]
            methods={}
            for m in ARMS:
                v=r['forecasts']['joint' if m=='certain' else 'trained' if m=='veto' else m]
                a=[action(x,1000000 if m=='certain' else 750000) for x in v]
                if m=='veto':
                    a=[x if y is None or y==x else -1 for x,y in zip(a,r['forced'],strict=True)]
                wrong=[x>=0 and x!=y for x,y in zip(a,truth)]
                methods[m]=dict(actions=a,correct=sum(x==y for x,y in zip(a,truth)),
                    wrong=sum(wrong),skip=a.count(-1),cost=4*sum(wrong)+a.count(-1),
                    actual=sum((x-y*1000000)**2 for x,y in zip(v,truth)),
                    deviation=sum((x-y)**2 for x,y in zip(v,joint)),
                    knownError=sum(w and c for w,c in zip(wrong,known)),
                    missed=sum(x<0 and c for x,c in zip(a,known)),
                    uncertain=sum(x>=0 and not c for x,c in zip(a,known)),
                    different=sum(x!=action(y) for x,y in zip(a,joint)))
            rows[s+'/'+key]=dict(known=sum(known),methods=methods,
                                    support=dict(zip(PROBS,r['support'],strict=True)))
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for seed in SEEDS:
        reg=rows[str(seed)+'/regression']['methods']
        checks[str(seed)+'/regression']=reg[MAIN]['correct']==reg['trained']['knownError']==4
    for size in fit['sizes']:
        for mode in SOURCES:
            tag=f'{size}/{mode}'
            blocks=[]
            for seed in SEEDS:
                k=f'{seed}/{tag}'
                r=[rows[k+'/'+str(i)] for i in range(96)]
                results={m:{v:sum(a['methods'][m][v] for a in r) for v in r[0]['methods'][m]
                            if v!='actions'} for m in ARMS}
                groups[k]=dict(known=sum(a['known'] for a in r),methods=results,
                               support={m:sum(a['support'][m] for a in r)/96 for m in PROBS})
                blocks.append(results)
                for m in ['trained','veto','force','project','fixed','local']:
                    checks[k+'/'+m]=results[MAIN]['cost']<=results[m]['cost']
                checks[k+'/known']=not results[MAIN]['knownError']
            for field in ('actual','cost'):
                checks[tag+'/'+field]=sum(a[MAIN][field] for a in blocks)<sum(a['trained'][field] for a in blocks)
    return dict(groups=groups,checks=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration))
    print('Checked long forecasts',doc['keep'])
