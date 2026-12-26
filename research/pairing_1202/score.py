"""Reconstruct each counterfactual pair from independent single-world scores."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

from lessons import SEEDS, METHODS, schedules

HERE = Path(__file__).resolve().parent


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)


def answer(z):
    assert len(z)==4 and all(map(math.isfinite,z))
    return z.index(max(z))


def old(z):
    assert len(z)==16
    return [answer(s)==i%4 for i,s in enumerate(z)]


def training(root,seed):
    folder=root/f'{seed}-base'
    base=read(folder/'train.json'); check=read(folder/'check.json')
    assert base['seed']==check['seed']==seed and base['method']=='base' and base['end']==0
    assert len(base['warm'])==16 and check['swap']<=1e-4 and check['across']>max(1e-4,10*check['swap'])
    start=old(base['old']);assert sum(start)==check['old']>=15
    plans=schedules(seed); reports={};all_rows=[]
    for method in METHODS:
        previous=base['finish'];rows=[];curve=[]
        for n in (24,48,72,96):
            meta=read(root/f'{seed}-{method}-s{n}'/'train.json')
            assert (meta['seed'],meta['method'],meta['start'],meta['end'])==(seed,method,n-24,n)
            assert meta['sources']==base['sources'] and meta['begin']==previous
            previous=meta['finish'];records=meta['records'];assert len(records)==24
            correct=[0,0,0]
            for r in records:
                assert r['step']==len(rows)+1 and math.isfinite(r['loss']) and math.isfinite(r['grad'])
                rows.append(r['rows'])
                for i,z in enumerate(r['prediction']):correct[i]+=answer(z)==r['rows'][i][3]
            curve.append(dict(end=n,correct=correct,loss=sum(x['loss'] for x in records)/24,old=sum(old(meta['old']))))
        assert len(rows)==96 and rows==json.loads(json.dumps(plans[method]))
        all_rows.append(Counter(json.dumps(row) for step in rows for row in step))
        finish=old(meta['old'])
        reports[method]=dict(shared=previous[0],before=sum(start),after=sum(finish),curve=curve,
                             offlineDamage=sum(a and not b for a,b in zip(start,finish)))
    assert all_rows[0]==all_rows[1] and reports['paired']['shared']!=reports['mixed']['shared']
    return dict(check=check,initial=base['finish'][0],training=reports)


def probe(root,seed,method,cue,trained):
    block=read(root/f'{seed}-{method}-c{cue}'/'trace.json.gz')
    assert (block['seed'],block['method'],block['cue'],block['shared'])==(seed,method,cue,trained['shared'])
    batches=block['batches'];assert [b['start'] for b in batches]==list(range(0,16,2))
    assert all(len(b['rows'])==8 and 0<=b['checked']<8 and 0<=b['diff']<=1e-4 for b in batches)
    assert len({b['storage'] for b in batches})==1
    rows=[r for b in batches for r in b['rows']]
    assert len({r['initial'] for r in rows})==1
    old_questions=[[16+i,24+j,32] for i in range(4) for j in range(4)]
    questions=[tuple([i,j,cue]) for i,j,_ in old_questions]
    axis=cue-34;table={};damage=0;changed=0;shifted=0
    for n,r in enumerate(rows):
        q=tuple(r['question']);y=r['receipt'];assert q==questions[n//4] and y==n%4
        assert r['queries'][0]==list(q) and r['queries'][3:]==old_questions
        assert len(r['after'])==len(r['frozen'])==19
        ref=rows[n-n%4]
        for current,prior_z in zip([r['prediction'],*r['frozen']],[ref['prediction'],*ref['frozen']],strict=True):
            assert answer(current)==answer(prior_z)
            assert max(abs(x-y) for x,y in zip(current,prior_z,strict=True))<=1e-4
        assert answer(r['prediction'])==answer(r['frozen'][0])
        prior=old(r['frozen'][3:]);assert sum(prior)==trained['after']
        damage+=sum(a and not b for a,b in zip(prior,old(r['after'][3:])))
        changed+=r['initial']!=r['updated']
        for j in range(3):
            query=tuple(r['queries'][j]);assert query in questions
            if j:
                diff=[(a-b)%4 for a,b in zip(query[:2],q[:2])]
                assert diff==([2,0] if j==1 else [0,2])
            role='same' if not j else ('related' if q[axis]==query[axis] else 'other')
            item=(query,y,role);assert item not in table
            before,after=answer(r['frozen'][j]),answer(r['after'][j])
            table[item]=(q,before,after)
            shifted+=before!=after
    assert len(table)==192
    detail=[];measures={}
    for mode in ('frozen','active','mismatch'):
        counters=Counter();count=0
        for q in questions:
            for y in range(4):
                for use in (range(4) if mode=='mismatch' else [y]):
                    if mode=='mismatch' and use==y:continue
                    entries=[table[q,use,k] for k in ('same','related','other')]
                    assert len({entry[1] for entry in entries})==1
                    a,b,c=[entry[1 if mode=='frozen' else 2] for entry in entries]
                    count+=1
                    counters['same']+=a==y
                    counters['related']+=b==y
                    counters['repeat']+=c==y
                    counters['joint']+=b==y and c!=y
                    counters['varies']+=b!=c
                    if mode=='active':
                        detail.append(dict(query=q,receipt=y,same=a,related=b,other=c,
                                           supports=[e[0] for e in entries[1:]],frozen=entries[0][1]))
        assert count==(192 if mode=='mismatch' else 64)
        measures[mode]=dict(counters,n=count,selectivity=(counters['related']-counters['repeat'])/count)
    assert all(measures['frozen'][k]==16 for k in ('same','related','repeat')) and measures['frozen']['joint']==0
    assert all(measures['active'][k]+measures['mismatch'][k]==64 for k in ('same','related','repeat'))
    a=measures['active']
    checks=dict(joint=a['joint']>=32,retention=trained['after']>=15 and trained['offlineDamage']==0 and damage<=51,
                selective=a['selectivity']>=.30)
    for k in ('same','related'):
        checks[k]=a[k]/64>=.60 and all(a[k]/64-measures[m][k]/measures[m]['n']>=.10 for m in ('frozen','mismatch'))
    return dict(method=method,cue=cue,metrics=measures,checks=checks,absolute=all(checks.values()),
                damage=damage,writes=changed,answerChanges=shifted,bytes=batches[0]['storage'],
                maxDiff=max(b['diff'] for b in batches),cases=detail)


def score(root):
    all_data=[]
    for seed in SEEDS:
        report=training(root,seed);report['seed']=seed;report['results']={}
        for cue in (34,35):
            comparisons={m:probe(root,seed,m,cue,report['training'][m]) for m in METHODS}
            a,b=(comparisons[m]['metrics']['active'] for m in METHODS)
            effect=(a['joint']-b['joint'])/64
            comparisons.update(effect=effect,passed=comparisons['paired']['absolute'] and effect>=.10)
            report['results'][str(cue)]=comparisons
        all_data.append(report)
    assert len({r['initial'] for r in all_data})==2
    return all_data


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',nargs='?',type=Path,default=HERE/'results')
    print(json.dumps(score(cli.parse_args().root),indent=2,allow_nan=False))
