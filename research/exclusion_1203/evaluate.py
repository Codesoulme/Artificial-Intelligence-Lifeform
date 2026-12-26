"""T1203. Read archived logits only. No model imports or parameter updates."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
from schedule import schedule, SEEDS, METHODS

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[0]/'pairing_1202'))
from score import read, old, probe


def training(root,seed):
    check=read(root/f'{seed}-base/check.json');base=read(root/f'{seed}-base/train.json')
    assert check['seed']==base['seed']==seed and base['method']=='base' and base['end']==0
    assert check['same'] and len(check['derivatives'])==12 and max(check['derivatives'])<=1e-7
    assert min(check['shift'],check['diff'])>1e-4 and len(base['warm'])==16
    before=old(base['old']);assert sum(before)==check['old']>=15
    steps=json.loads(json.dumps(schedule(seed)));assert steps[0]==check['first']
    seen={tuple(p[1]) for p,n,o in steps};assert len(seen)==8
    methods={}
    for method in METHODS:
        previous=base['finish'];curve=[]
        for n in range(24,97,24):
            b=read(root/f'{seed}-{method}-s{n}/train.json')
            assert (b['seed'],b['method'],b['start'],b['end'])==(seed,method,n-24,n)
            assert b['sources']==base['sources'] and b['begin']==previous and len(b['records'])==24
            previous=b['finish'];counts=[0,0,0];losses=[]
            for i,r in enumerate(b['records'],n-24):
                assert r['rows']==steps[i] and r['step']==i+1 and math.isfinite(r['grad'])
                assert math.isfinite(r['loss']);losses.append(r['loss'])
                for j,(row,z) in enumerate(zip(r['rows'],r['prediction'],strict=True)):
                    assert len(z)==4 and all(map(math.isfinite,z))
                    counts[j]+=((z.index(max(z))==row[2])!=(j==1)) if j<2 else z.index(max(z))==row[3]
            after=old(b['old']);curve.append(dict(end=n,counts=counts,old=sum(after),meanLoss=sum(losses)/24))
        methods[method]=dict(before=sum(before),after=sum(after),shared=previous[0],curve=curve,
                             offlineDamage=sum(x and not y for x,y in zip(before,after)))
    assert methods['full']['shared']!=methods['exclude']['shared']
    return check,methods,seen


def joint(r):return r['related']==r['receipt'] and r['other']!=r['receipt']


def pre_feedback(root,seed,method,cue):
    block=read(root/f'{seed}-{method}-c{cue}'/'trace.json.gz')
    table={}
    for part in block['batches']:
        for r in part['rows']:
            for q,z in zip(r['queries'][:3],r['frozen'][:3],strict=True):
                table[tuple(r['question']),r['receipt'],tuple(q)]=z.index(max(z))
    assert len(table)==192
    return table


def regroup(arm,opposite,seen,pre):
    groups={'held':Counter(),'trained':Counter()}
    for r,wrong in zip(arm['cases'],opposite['cases'],strict=True):
        assert r['receipt']==wrong['receipt'] and r['query'][:2]==wrong['query'][:2]
        assert r['query'][2]+wrong['query'][2]==69
        assert [s[:2] for s in r['supports']]==[s[:2] for s in reversed(wrong['supports'])]
        # The same coordinates exchange roles when the cue changes.
        # The world judged related under the real cue is 'other' in the opposite set.
        y=r['receipt'];r['wrong']=[wrong['other'],wrong['related']]
        r['held']=tuple(r['query']) not in seen
        c=groups['held' if r['held'] else 'trained']
        c['n']+=1;c['joint']+=joint(r);c['wrong']+=r['wrong'][0]==y and r['wrong'][1]!=y
        u,v=[pre[tuple(s),y,tuple(r['query'])] for s in r['supports']]
        assert u==v==r['frozen']
        c['frozen']+=u==y and v!=y
        c['related']+=r['related']==y;c['repeat']+=r['other']==y;c['varies']+=r['related']!=r['other']
    assert [counts['n'] for counts in groups.values()]==[48,16]
    assert sum(c['joint'] for c in groups.values())==arm['metrics']['active']['joint']
    return groups


def evaluate(root):
    reports=[]
    for seed in SEEDS:
        check,train,seen=training(root,seed)
        arms={(m,c):probe(root,seed,m,c,train[m]) for m in METHODS for c in (34,35)}
        res={}
        for c in (34,35):
            pair={m:arms[m,c] for m in METHODS}
            for m,r in pair.items():
                for k in ('checks','absolute'):del r[k]  # replace T1202 gates with the T1203 plan
                r['groups']=regroup(r,arms[m,69-c],seen,pre_feedback(root,seed,m,c))
                a=r['metrics']['active'];h=r['groups']['held']
                r['gates']=dict(held=h['joint']>=24,frozen=h['joint']-h['frozen']>=5,
                    wrong=h['joint']-h['wrong']>=5,allPairs=a['joint']>=32,same=a['same']>=39,
                    related=a['related']>=39,selective=a['related']-a['repeat']>=20,
                    retained=train[m]['offlineDamage']==0 and r['damage']<=51)
            wins=losses=both=0
            for a,b in zip(pair['full']['cases'],pair['exclude']['cases'],strict=True):
                assert all(a[x]==b[x] for x in ('query','supports','receipt','held'))
                if not a['held']:continue
                wins+=joint(b) and not joint(a);losses+=joint(a) and not joint(b);both+=joint(a) and joint(b)
            assert wins-losses==pair['exclude']['groups']['held']['joint']-pair['full']['groups']['held']['joint']
            pair.update(wins=wins,losses=losses,both=both,passed=wins-losses>=5 and all(pair['exclude']['gates'].values()))
            res[str(c)]=pair
        reports.append(dict(seed=seed,check=check,training=train,results=res))
    return json.loads(json.dumps(reports,allow_nan=False))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',nargs='?',type=Path,default=HERE/'results')
    print(json.dumps(evaluate(cli.parse_args().root),allow_nan=False,indent=2))
