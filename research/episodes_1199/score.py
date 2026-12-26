"""Read-only scoring and leakage checks, independent of model code."""
import argparse
import gzip
import itertools
import json
from pathlib import Path
import numpy as np

STEPS=(0,1,2,4,5,8)
ORDER=('frozen','fast','inplace','joint','off','sgd','table','oneFrozen','oneFast',
       'hint','swap','oneHint','oneSwap','shift')
PERMS=list(itertools.permutations(range(4)))


def read(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)


def training(root,batch):
    records={};ids={};start={};seen=set();curves={}
    for condition in ('single','multi'):
        records[condition]=[]
        for end in (24,48,72,96):
            r=read(root/f'b{batch}-{condition}-{end}/train.json')
            assert (r['seed'],r['condition'],r['start'],r['end'])==(278000+1000*batch,condition,end-24,end)
            if end==24:start[condition]=r['begin']
            else:assert r['begin']==last
            last=r['finish']
            records[condition]+=r['records']
        ids[condition]=last[0]
        curves[condition]=[]
        for i in range(0,96,24):
            block=records[condition][i:i+24]
            curves[condition].append(dict(correct=np.array([s['correct'] for s in block]).sum(0).tolist(),
                task=float(np.mean([s['detail']['task'] for s in block]))))
    assert start['single']==start['multi'] and ids['single']!=ids['multi']
    for i,(s,m) in enumerate(zip(records['single'],records['multi'],strict=True)):
        assert s['step']==m['step']==i+1 and s['words']==m['words']
        assert len(s['words'])==4
        for j,qs in enumerate(s['words']):
            assert len(set(map(tuple,qs)))==len(qs)==8 and all(q[2]==32+j for q in qs)
            assert s['labels'][j]==[q[1]-23 for q in qs]
            axis,idx=m['rules'][j]
            assert axis in (0,1) and idx in range(8)
            if j==0:assert (axis,idx)==(1,0)
            if j>=2:assert axis==j-2
            perm=tuple((v+idx%4)%4 for v in PERMS[idx//4])
            assert m['labels'][j]==[1+perm[q[axis]%8] for q in qs]
            seen.add(perm)
    assert len(seen)==8 and len(records['multi'])==96
    return ids,seen,curves


def known(w,axes):
    result=[]
    for n in STEPS:
        feasible=[(a,p) for a in axes for p in PERMS if all(p[q[a]%8]==y for q,y in zip(w['teach'][:n],w['feedback'][:n]))]
        assert feasible
        result.append([len({p[q[a]%8] for a,p in feasible})==1 for q in w['test']])
    return result


def evaluate(root,batch):
    ids,seen,curves=training(root,batch)
    cases=[];maps=set();deviation=0.
    for i in range(8):
        block=read(root/f'b{batch}-world-{i}/trace.json.gz')
        assert block['shared']==ids and block['batch']==batch and block['index']==i
        assert [a[0] for a in block['arms']]==list(ORDER)
        left,right=block['cases']
        assert all(left['world'][k]==right['world'][k] for k in ('teach','test','rule','seed'))
        for a,c in enumerate(block['cases']):
            w=c['world'];perm=tuple(w['rule']);maps.add(perm)
            assert w['seed']==278100+batch*1000+i and w['axis']==a and perm in PERMS and perm not in seen
            assert len(w['teach'])==len(w['test'])==8
            qs=w['teach']+w['test']
            assert set(map(tuple,qs))==set(itertools.product(range(16,20),range(24,28),[33]))
            assert [perm[q[a]%8] for q in qs]==w['feedback']+w['labels']
            assert set(c['checks'])=={'fast','oneFast','hint','swap','oneHint','oneSwap','shift'}
            deviation=max(deviation,max(c['checks'].values()));assert deviation<=.0001
            r=c['results'];assert set(r)==set(ORDER)
            for k in ('stream','snapshots'):assert r['fast'][k]==r['off'][k]
            for k in ORDER:
                assert [v['n'] for v in r[k]['snapshots']]==list(STEPS)
                assert [v['receipt'] for v in r[k]['stream']]==[(y+int(k=='shift'))%4 for y in w['feedback']]
                for j,n in enumerate(STEPS[1:],1):
                    assert r[k]['snapshots'][j]['state']==r[k]['stream'][n-1]['state']
            for k in ('frozen','oneFrozen'):
                assert all(t['new']==r[k]['snapshots'][0]['new'] and t['old']==r[k]['snapshots'][0]['old'] for t in r[k]['snapshots'])
            cases.append(c)
    assert len(maps)==8
    target=np.array([c['world']['labels'] for c in cases])[:,None,:]
    sufficient=np.array([known(c['world'],(0,1)) for c in cases]);cued=np.array([known(c['world'],[c['world']['axis']]) for c in cases])
    assert sufficient[:,4:].all() and cued[:,3:].all()
    summary={};correct={};cluster={};answers={}
    def counts(a):return a.sum((0,2)).tolist()
    for method in ORDER:
        tr=[c['results'][method] for c in cases]
        def top(field):
            z=np.array([[s[field] for s in r['snapshots']] for r in tr]);assert np.isfinite(z).all()
            return z if method=='table' else z.argmax(-1)
        pred=top('new');answers[method]=pred
        good=pred==((target+int(method=='shift'))%4)
        correct[method]=good;cluster[method]=good.reshape(8,2,6,8).mean((1,3))
        old=top('old')==np.tile(np.arange(4),4);damage=old[:,:1]&~old
        evidence=cued if method in ('hint','oneHint') else sufficient
        hits=good.sum(-1)>=6
        assert len({r['bytes'] for r in tr})==1
        summary[method]=dict(correct=counts(good),damage=counts(damage),old=counts(old),bytes=tr[0]['bytes'],
            sufficientRight=counts(good&evidence),sufficientWrong=counts(~good&evidence),insufficientRight=counts(good&~evidence),
            byAxis=[int(good[a::2,-1].sum()) for a in (0,1)],perWorld=good.sum(2).tolist(),
            first75=[next((n for n,v in zip(STEPS,row) if v),None) for row in hits])
    assert np.array_equal(answers['off'],answers['fast'])
    assert np.array_equal(answers['fast'][:,0],answers['shift'][:,0])
    assert np.array_equal(answers['fast'][:,0],answers['frozen'][:,0])
    both=counts(correct['fast']&correct['shift'])
    follows=counts((answers['fast']+1)%4==answers['shift'])
    flips=counts(answers['fast']!=answers['frozen'])
    ix=np.random.default_rng(1199+batch).integers(8,size=(5000,8))
    comparisons={}
    for m,k in [('fast','frozen'),('fast','oneFast'),('oneFast','oneFrozen'),('frozen','oneFrozen'),
                ('hint','swap'),('hint','fast'),('oneHint','oneSwap'),('joint','off'),('inplace','frozen'),
                ('joint','sgd'),('joint','inplace'),('fast','table')]:
        comparisons[m+'-'+k]=cluster[m]-cluster[k]
    comparisons['interaction']=comparisons['fast-frozen']-comparisons['oneFast-oneFrozen']
    effects={}
    for key,d in comparisons.items():
        lo,hi=np.quantile(d[ix].mean(1),[.025,.975],axis=0)
        effects[key]=dict(mean=d.mean(0).tolist(),low=lo.tolist(),high=hi.tolist(),clusters=d[:,-1].tolist())
    def win(k):return effects[k]['mean'][-1]>=.05 and effects[k]['low'][-1]>0
    def retention(m):return summary[m]['old'][0]>=240 and max(summary[m]['damage'])<=12.8
    checks=dict(accuracy=summary['fast']['correct'][-1]>=76.8,vsFrozen=win('fast-frozen'),vsSingle=win('fast-oneFast'),
                interaction=effects['interaction']['low'][-1]>0,follow=both[-1]>=76.8,retention=retention('fast'))
    down=dict(switch=win('joint-off'),accuracy=summary['joint']['correct'][-1]>=76.8,retention=retention('joint'),
              vsSGD=effects['joint-sgd']['mean'][-1]>=0,vsInplace=effects['joint-inplace']['mean'][-1]>=0)
    return dict(batch=batch,ids=ids,curves=curves,training=sorted(seen),testing=sorted(maps),
                hiddenKnown=counts(sufficient),cuedKnown=counts(cued),summary=summary,effects=effects,
                both=both,follows=follows,flips=flips,maxDeviation=deviation,checks=checks,third=down,
                passed=dict(main=all(checks.values()),cue=win('hint-swap'),third=all(down.values())))


def score(root):
    a,b=[evaluate(root,i) for i in range(2)]
    assert not set(a['testing'])&set(b['testing']) and a['training']==b['training']
    assert len(set(a['ids'].values())|set(b['ids'].values()))==4
    return [a,b]


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('root',type=Path)
    print(json.dumps(score(cli.parse_args().root),allow_nan=False,indent=2))
