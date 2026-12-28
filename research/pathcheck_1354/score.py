"""Attribute each abstention to ambiguity or insufficient inference."""
from pathlib import Path
import sys
import time
from train import ROOT,SEEDS,MAIN,ARMS,read,save,digest,inputs,ITEMS,teacher


def bits(p):
    return [(p>>i)&1 for i in range(6)]


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        results=read(root/(seed+'.json.gz'))
        tests=inputs(seed)[0]
        for n in fit['lengths']:
            for p,r in enumerate(results[str(n)]):
                keep=[i for i in range(64) if all(teacher(i,ITEMS[q])==a for q,a in zip(r['ids'],r['feedback']))]
                assert p in keep
                targets=[{teacher(i,test) for i in keep} for test in tests]
                truth=[teacher(p,test) for test in tests]
                known=[len(x)==1 for x in targets]
                methods={}
                for m,d in r['methods'].items():
                    a=d['answers']
                    tables=d['tables']
                    feasible=[i for i in range(64) if any(all(v in z for v,z in zip(bits(i),b)) for b in tables)]
                    methods[m]=dict(right=sum(x==y for x,y in zip(a,truth)),
                        wrong=sum(x is not None and x!=y for x,y in zip(a,truth)),
                        skip=a.count(None),miss=sum(k and x is None for x,k in zip(a,known)),
                        unsafe=sum(not k and x is not None for x,k in zip(a,known)),
                        lost=int(p not in feasible),excluded=int(not set(keep)<=set(feasible)),
                        empty=int(not tables),single=int(len(feasible)==1),split=int(d['pos'] is not None))
                tag='seen' if p in fit['seen'] else 'new'
                rows[f'{seed}/{n}/{tag}/{p}']=dict(keep=keep,known=known,truth=truth,methods=methods)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for n in fit['lengths']:
            for tag in ('seen','new'):
                k=f'{seed}/{n}/{tag}'
                block=[v for name,v in rows.items() if name.startswith(k+'/')]
                a=sum(sum(v['known']) for v in block)
                methods={m:{f:sum(v['methods'][m][f] for v in block) for f in block[0]['methods'][m]} for m in ARMS}
                groups[k]=dict(n=len(block),known=a,unique=sum(len(v['keep'])==1 for v in block),methods=methods)
                d=methods[MAIN]
                checks[k+'/sound']=not any(d[f] for f in ('wrong','unsafe','lost','excluded','empty'))
                checks[k+'/coverage']=d['right']*20>=a*19
                if n==6 and tag=='new':
                    checks[k+'/direct']=d['right']>methods['direct']['right']
        def total(m):
            return sum(groups[f'{seed}/{n}/new']['methods'][m]['right'] for n in fit['lengths'])
        checks[seed+'/benefit']=total(MAIN)>max(total('first'),total('local'))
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
    print('Checked constrained inference',doc['keep'])
