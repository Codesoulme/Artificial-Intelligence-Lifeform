"""Hold out whole combinations and bound the information in unordered question lists."""
from pathlib import Path
import sys
import time
from train import (ROOT,SEEDS,read,save,digest,records,np,BITS,ITEMS,predictions,
                   archive)
from ordered_1352.train import compatible


def respond(table,tests):
    result=[]
    for v in tests:
        a=v['start']
        for op in v['ops']:
            a=table[op*2+a]
        result.append(a)
    return result


def evaluate(fit,root=ROOT/'results'):
    rows={}
    for seed in map(str,SEEDS):
        data=read(root/(seed+'.json.gz'))
        cfg,qs,bits,actual=records(seed)
        tests=cfg['test']
        table=predictions(ITEMS)
        out=[]
        for p in range(64):
            gold=BITS[p].tolist()
            guesses={m:[int(v>0) for v in s[p]] for m,s in data['scores'].items()}
            choices={m:respond(g,tests) for m,g in guesses.items()}
            ids=qs[p].tolist()
            keep=compatible(table,ids,bits[p])
            candidates=predictions(tests)[:,keep]
            choices['exact']=[int(x[0]) if len(set(x))==1 else -1 for x in candidates]
            replay=None
            if p in cfg['people']:
                j=cfg['people'].index(p)
                replay=dict(answer=actual[j].tolist(),guess=[int(v>0) for v in data['replay'][j]])
            out.append(dict(gold=gold,want=respond(gold,tests),ids=ids,answers=bits[p].tolist(),
                guesses=guesses,choices=choices,replay=replay))
        rows[seed]=out
    return rows


def score(rows,fit):
    groups={}
    checks={}
    for seed,allrows in rows.items():
        for seen,tag in [(False,'new'),(True,'seen')]:
            key=seed+'/'+tag
            block=[r for p,r in enumerate(allrows) if (p in fit['seen'])==seen]
            buckets={}
            for r in block:
                buckets.setdefault(tuple(sorted(r['ids'])),[]).append(r['want'])
            bound=0
            for labels in buckets.values():
                for col in zip(*labels):
                    bound+=max(col.count(0),col.count(1))
            rates={}
            for m in ('full','list','answers','shift'):
                rates[m]=dict(bits=sum(sum(x==y for x,y in zip(r['gold'],r['guesses'][m])) for r in block),
                              whole=sum(r['gold']==r['guesses'][m] for r in block),
                              right=sum(sum(x==y for x,y in zip(r['want'],r['choices'][m])) for r in block))
            exact=sum(sum(x==y for x,y in zip(r['want'],r['choices']['exact'])) for r in block)
            replay=[r for r in block if r['replay'] is not None]
            mismatch=sum(r['answers']!=r['replay']['answer'] or r['guesses']['full']!=r['replay']['guess'] for r in replay)
            groups[key]=dict(rates=rates,n=len(block),exact=exact,lists=len(buckets),bound=bound,
                             replay=len(replay),mismatch=mismatch)
            f=rates['full']
            checks[key+'/archive']=not mismatch and exact==16*len(block)
            if seen:
                checks[key+'/known']=f['right']>=576
            else:
                checks[key+'/bits']=f['bits']>=130
                checks[key+'/whole']=f['whole']>=18
                checks[key+'/long']=f['right']>=346
                checks[key+'/advantage']=all(f['right']>rates[m]['right'] for m in ('list','answers','shift'))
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
    print('Checked induced transitions',doc['keep'])
