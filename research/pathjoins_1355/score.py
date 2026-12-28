"""Attribute omissions using nested predictions and a separate exhaustive reference."""
from pathlib import Path
import sys
import time
from train import ROOT,SEEDS,read,save,digest,pool,teacher,MAIN


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        records=read(root/(seed+'.json.gz'))
        for key,r in records.items():
            mode,s=key.split('/')
            size=5 if mode=='random5' else 3
            bank=pool(size)
            keep=[p for p in range(4**size) if all(teacher(p,bank[i])==v for i,v in zip(r['ids'],r['answers']))]
            assert int(s) in keep
            targets=[{teacher(p,q) for p in keep} for q in r['tests']]
            truth=[teacher(int(s),q) for q in r['tests']]
            known=[len(x)==1 for x in targets]
            methods={}
            for m,answers in r['result'].items():
                methods[m]=dict(right=sum(x==y for x,y in zip(answers,truth)),
                    wrong=sum(x is not None and x!=y for x,y in zip(answers,truth)),
                    unsafe=sum(x is not None and not y for x,y in zip(answers,known)),
                    miss=sum(x is None and y for x,y in zip(answers,known)))
            regress=0
            for m in r['arms']:
                chain=[r['result'][k] for k in (m,m+'Bound','all','joined')]
                for a,b in zip(chain,chain[1:]):
                    regress+=sum(x is not None and x!=y for x,y in zip(a,b))
            rows[seed+'/'+key]=dict(known=known,truth=truth,candidates=len(keep),methods=methods,
                peak=r['peak'],merged=r['merged'],splits=sum(x is not None for x in r['positions']),regress=regress)
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for seed in map(str,SEEDS):
        for mode in ('active','random3','random5'):
            key=seed+'/'+mode
            block=[v for k,v in rows.items() if k.startswith(key+'/')]
            assert len(block)==64
            methods={m:{field:sum(r['methods'][m][field] for r in block) for field in stats}
                     for m,stats in block[0]['methods'].items()}
            known=sum(sum(r['known']) for r in block)
            reg=sum(r['regress'] for r in block)
            groups[key]=dict(known=known,methods=methods,peak=max(v['peak'] for v in block),regress=reg,
                splits=sum(v['splits'] for v in block),merged=sum(v['merged'] for v in block),
                candidates=sum(v['candidates'] for v in block))
            checks[key+'/sound']=reg==0 and all(v['wrong']==v['unsafe']==0 for v in methods.values())
            checks[key+'/exact']=methods['joined']['right']==known and methods['joined']['miss']==0
            checks[key+'/coverage']=20*methods['all']['right']>=19*known
    for size in (3,5):
        def total(m):
            return sum(v['methods'][m]['right'] for k,v in groups.items() if k.endswith('5')==(size==5))
        checks[str(size)+'/gain']=total('all')>total('firstBound')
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
    print('Checked path comparisons',doc['keep'])
