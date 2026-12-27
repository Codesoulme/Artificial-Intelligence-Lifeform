"""Independent step, state, decision and loss audit."""
from pathlib import Path
from collections import Counter,defaultdict
import json,gzip,sys
from fractions import Fraction

ROOT=Path(__file__).resolve().parent


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def best(pair,p):
    a,b=pair
    values=[Fraction(x)*p+Fraction(y)*(100-p) for x,y in zip(a,b,strict=True)]
    return values.index(max(values))


def hypothesis(pred):
    targets=[]
    for side in [pred[:3],pred[3:]]:
        unseen=set(range(4)).difference(side)
        targets.append(unseen.pop() if len(unseen)==1 else None)
    return targets


def audit(out,features=ROOT/'results'):
    base=read(ROOT.parent/'blend_1261/results/decisions.json.gz')
    refs=read(ROOT.parent/'trigger_1257/results/decisions.json.gz')
    rows=read(out/'decisions.json.gz')
    doc=read(out/'score.json')
    assert len(rows)==3456 and set(rows)==set(base)==set(refs)
    blocks=set()
    for name,r in sorted(base.items()):
        t=int(name[-1])
        if not 2<=t<=6:
            continue
        a=base[name[:-1]+str(t-1)]['arms']['equal']['pred']
        b=r['arms']['equal']['pred']
        if any(y is not None and y!=z for y,z in zip(a,b)):
            tag,seed,cue,n,_=name.split('-')
            blocks.add((tag,int(seed),int(cue),(int(n)//8)*8))
    assert len(blocks)==3
    updates={}
    for tag,seed,cue,start in blocks:
        obj=read(features/f'{seed}-c{cue}-{tag}.json.gz')
        assert obj['start']==start and len(obj['rows'])==8
        for i,case in enumerate(obj['rows'],start):
            for t,event in enumerate(case['steps'],1):
                updates[f'{tag}-{seed}-{cue}-{i:02}-{t}']=event
    assert len(updates)==216
    metrics=defaultdict(Counter)
    failures=defaultdict(set)
    effects=Counter()
    changes={}
    triggers={}
    for key,r in sorted(rows.items()):
        t=int(key[-1])
        ref=refs[key]
        data=ref['arms']['when']
        if t==1:
            order=[]
            bank=[None]*6
            prior=[None]*6
            fork=False
            revisions=[]
        i=ref['slot']
        bank[i]=ref['labels'][i]
        assert r['slot']==i and r['labels']==bank and r['prior']==revisions
        assert r['live']==(key in updates)
        observed=updates.get(key)
        if observed:
            assert observed['item']==i and observed['receipt']==bank[i]
            v=observed['read']
            assert v['state']==observed['end']!=observed['prepared']
            if t>1:
                diag=observed['diagnostic']
                proposal=[None]*6
                for ix,j in enumerate(order):
                    assert best(diag['before'][ix],50)==prior[j]
                    proposal[j]=best(diag['candidate'][ix],50)
                if not fork and t<=6:
                    assert diag['trial']==data['state']
                if not observed['protection']:
                    assert diag['trial']==v['state']
            else:
                proposal=None
        elif t>=7:
            proposal=ref['proposal']
        else:
            proposal=prior.copy() if t>1 else None
            for j in order:
                assert data['protected'][j]==prior[j]
        assert r['candidate']==proposal
        altered=sorted(j for j in order if j!=i and prior[j]!=proposal[j])
        assert r['changed']==altered
        if observed:
            assert bool(observed['protection'])==bool(altered)
            if altered:
                for stats in observed['protection'].values():
                    assert stats['rank']==min(t,6)
                    assert stats['spill']<=1e-6 and stats['stay']<=1e-6
        if altered:
            triggers[key]=altered
            effects['early' if t<=6 else 'late']+=1
            if t<=6 and not fork:
                effects['newFork']+=1
                fork=True
        assert r['fork']==fork
        if observed and not fork:
            assert observed['end']==data['state']
        if t<=6:
            order.append(i)
        else:
            revisions.append(i)
        goals=[]
        for side in [bank[:3],bank[3:]]:
            kind='early' if None in side else 'complete' if len(set(side))==3 else 'conflict'
            goals.append(dict(kind=kind,gold=6-sum(side) if kind=='complete' else None))
        assert r['table']==goals
        baseline=None
        for mode in ['base','fit','early','earlyFit']:
            live=observed and mode.startswith('early')
            p=57 if mode in ('fit','earlyFit') else 50
            if live:
                scores=v['score'][2:8]
                active=[sum(x)/2>.99 for x in v['coverage']]
                old=[]
                for j in range(8,24):
                    z=v['rank'][j]
                    old.append(max(range(4),key=z.__getitem__))
            else:
                scores=base[key]['scores']
                active=data['active']
                old=data['protected'][6:]
            pred=[best(scores[j],p) if active[j+2] else None for j in range(6)]
            arm=r['arms'][mode]
            assert arm==dict(pred=pred,active=active,old=old,targets=hypothesis(pred))
            errors=set()
            counts=Counter(n=1)
            for j,y in enumerate(bank):
                if y is not None and y!=pred[j]:
                    errors.add(f'item{j}')
                    counts['last' if i==j else 'previous']+=1
                    if j in r['prior']:
                        counts['forgot']+=1
            for j,y in enumerate(goals):
                a=arm['targets'][j]
                if a!=y['gold']:
                    errors.add(f'target{j}')
                    counts['miss' if a is None else y['kind']+'Err']+=1
            for j,g in enumerate(old):
                if g!=j%4:
                    errors.add(f'old{j}')
                    counts['old']+=1
            for j,on in enumerate(active):
                if on!=(j-2 in order):
                    errors.add(f'route{j}')
                    counts['route']+=1
            if baseline is None:
                baseline=errors
            counts['fixed']=len(baseline-errors)
            counts['lost']=len(errors-baseline)
            if errors or baseline:
                changes.setdefault(key,{})[mode]=sorted(errors)
            for g in ('all',key[:2],'live' if observed else 'reused'):
                label=g+'-'+mode
                metrics[label].update(counts)
                if errors:
                    failures[label].add(key[:-2])
        after=r['arms']['early']['pred']
        for j in order:
            if i==j:
                continue
            if prior[j]==bank[j] and proposal[j]!=bank[j]:
                effects['damage']+=1
                effects['prevented']+=int(after[j]==bank[j])
            if proposal[j]==bank[j]:
                effects['worsened']+=int(after[j]!=bank[j])
                if prior[j]!=bank[j]:
                    effects['restored']+=1
                    effects['blocked']+=int(after[j]!=bank[j])
        prior=after
    assert triggers==doc['triggers'] and changes==doc['changes'] and Counter(doc['counts'])==effects
    assert set(metrics)==set(doc['groups'])
    for label,stats in metrics.items():
        stats['perfect']=stats['n']//9-len(failures[label])
        assert stats==Counter(doc['groups'][label]),label
    assert doc['passes']==(not failures['all-early'] and not effects['blocked'])
    print('Verified 216 new steps, 3240 reused steps, four paired decisions and all triggers.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(*map(Path,sys.argv[1:])) if len(sys.argv)>1 else audit(ROOT/'results')
