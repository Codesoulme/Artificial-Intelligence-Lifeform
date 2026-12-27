"""Independent verification from raw observations and live candidate readings."""
from pathlib import Path
from collections import Counter, defaultdict
import json, gzip, sys
HERE=Path(__file__).resolve().parent


def read(p):return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def derive(v,slot,receipt,local):
    active=[]; ans=[]
    for i in range(24):
        scope=sum(v['fraction'][i])/2>.125
        assert scope==bool(v['scope'][i])
        active.append((scope or local) and sum(v['coverage'][i])/2>.99)
        if active[i]:
            x,y=v['score'][i]; f=lambda j:x[j]+y[j]
        elif scope and sum(v['value'][i]):f=lambda j:-v['value'][i][j]
        else:f=lambda j:v['before'][i][j]
        ans.append(max(range(4),key=f))
    targets=[]
    for i in (0,1):
        start=2+3*i; x,y,z=ans[start:start+3]
        ready=bool(v['scope'][i]) and not active[i] and active[start:start+3]==[True]*3
        diff=x!=y and y!=z and x!=z
        targets.append(dict(raw=ans[i],covered=ready,distinct=diff,answer=ans[i] if ready and diff else None))
    x,y=v['score'][2+slot]; avg=list(map(sum,zip(x,y))); a=avg.pop(receipt)
    return dict(state=v['state'],targets=targets,active=active,protected=ans[2:],
        layers=[max(range(4),key=s.__getitem__) for s in (x,y)],margin=(a-max(avg))/2)


def top(pair):
    values=list(map(sum,zip(*pair,strict=True)))
    assert len(values)==4
    return values.index(max(values))


def check_view(v,bank,slot,targets,changed,c):
    errors=set()
    pred=v['protected']
    assert len(pred)==22 and len(v['active'])==24
    for i,y in enumerate(bank):
        if y is None:
            continue
        c['prior']+=int(i!=slot)
        if pred[i]!=y:
            errors.add(('memory',i))
            c['last' if i==slot else 'previous']+=1
        if i in changed:
            c['retain']+=1
            c['forgot']+=int(pred[i]!=y)
    for i,guess in enumerate(pred[6:]):
        if guess!=i%4:
            errors.add(('old',i))
            c['old']+=1
    expected=[False,False]+[y is not None for y in bank]+[False]*16
    for i,(a,b) in enumerate(zip(v['active'],expected,strict=True)):
        if a!=b:
            errors.add(('route',i))
            c['route']+=1
    for i,test in enumerate(targets):
        a=v['targets'][i]['answer']
        if test['kind']=='complete':
            c['complete']+=1
            c['held']+=int(a is None)
        if a!=test['gold']:
            c[test['kind']+'Err']+=1
            errors.add(('query',i))
    return errors


def data(tag,seed,cue,features):
    origin=HERE.parent
    stem=f'{seed}-c{cue}-'
    def record(root,kind):
        r=read(root/(stem+kind+'.json.gz'))
        assert r['first']==cue and r['seed']==seed and r['mode']==kind
        assert r['keyGap']<=1e-6 and r['reverseGap']<=1e-6 and len(r['rows'])==24
        return r
    if tag=='aa':
        x=record(origin/'successive_1250/results','clear')
        y=record(origin/'shield_1253/results','clear')
    elif tag=='bb':
        x=record(origin/'shift_1254/results','clear')
        y=record(origin/'shift_1254/results','shield')
    else:
        x=record(origin/'cross_1255/results',tag)
        y=record(features,tag+'-always')
    # Decide whether replay is required directly from the ordinary readings.
    differs=False
    for case in x['rows']:
        steps=case['steps']
        for left,right in zip(steps[5:8],steps[6:9],strict=True):
            for j in range(6):
                if right['item']!=j:
                    differs |= top(left['read']['score'][j+2])!=top(right['read']['score'][j+2])
    z=record(features,tag+'-when') if differs else x
    assert x['questions']==y['questions']==z['questions']
    return dict(plain=x,always=y,when=z),differs


def audit(out,features=HERE/'results'):
    report=read(out/'score.json')
    rows=read(out/'decisions.json.gz')
    checked=set()
    recovery={}
    effects={}
    groups=list(('aa','ab','ba','bb'))
    for tag in groups:
        totals=defaultdict(Counter)
        damage=defaultdict(list)
        for seed in [282000,283000]:
            for cue in [34,35]:
                raw,live=data(tag,seed,cue,features)
                for n in range(24):
                    seq=[]
                    changed=[]
                    bank=[None]*6
                    failed=set()
                    last={}
                    diverged=False
                    for t in range(9):
                        name=f'{tag}-{seed}-{cue}-{n:02}-{t+1}'
                        assert name not in checked
                        checked.add(name)
                        row=rows[name]
                        assert row['live']==live and set(row['arms'])==set(raw)
                        step={m:r['rows'][n]['steps'][t] for m,r in raw.items()}
                        (slot,y),={(s['item'],s['receipt']) for s in step.values()}
                        if t<6:
                            assert bank[slot] is None
                            seq.append(slot)
                        else:
                            assert slot not in changed and bank[slot]!=y
                        bank[slot]=y
                        assert row['labels']==bank and row['slot']==slot and row['priorChanges']==changed
                        targets=[]
                        for side in [bank[:3],bank[3:]]:
                            remaining=set(range(4)).difference(side)
                            kind='early' if None in side else 'conflict' if len(remaining)>1 else 'complete'
                            targets.append(dict(kind=kind,gold=min(remaining) if kind=='complete' else None))
                        assert row['table']==targets
                        now={}
                        errs={}
                        for m,event in step.items():
                            obs=event['read'] or step['plain']['read']
                            assert obs['state']==event.get('end',obs['state']) and obs['state']!=event['prepared']
                            view=derive(obs,slot,y,True)
                            assert row['arms'][m]==view
                            now[m]=view['protected'][:6]
                            errs[m]=check_view(view,bank,slot,targets,changed,totals[m])
                            if errs[m]:
                                failed.add(m)
                            if t<6:
                                assert view==row['arms']['plain']
                                continue
                            assert set(event['projection'])=={'m2.','m4.'}
                            for stats in event['projection'].values():
                                assert stats['den']>0 and stats['after']<=max(1e-6,stats['before']/10000)
                            for j in range(6):
                                if j==slot:
                                    continue
                                if last[m][j]==bank[j] and now[m][j]!=bank[j]:
                                    totals[m]['damage']+=1
                                    damage[m].append(f'{name}/{j}')
                                if last[m][j]!=bank[j] and now[m][j]==bank[j]:
                                    totals[m]['restored']+=1
                            totals[m]['calls']+=int(event.get('protection') is not None)
                        for m in raw:
                            totals[m]['gained']+=len(errs['plain']-errs[m])
                            totals[m]['lost']+=len(errs[m]-errs['plain'])
                        if t>=6:
                            event=step['when']
                            if live:
                                diag=event['diagnostic']
                                trial=[top(diag['candidate'][seq.index(j)]) for j in range(6)]
                                assert [top(diag['before'][seq.index(j)]) for j in range(6)]==last['when']
                                if not diverged:
                                    assert diag['trial']==step['plain']['read']['state']
                                if not event['protection']:
                                    assert diag['trial']==event['end'] and now['when']==trial
                            else:
                                trial=now['plain']
                            differing=[j for j in range(6) if j!=slot and last['when'][j]!=trial[j]]
                            assert bool(event.get('protection'))==bool(differing)
                            assert step['always']['protection'] and not step['plain'].get('protection')
                            assert row['proposal']==trial and row['trigger']==differing
                            diverged=diverged or bool(differing)
                            count=totals['when']
                            for j,ans in enumerate(bank):
                                ref=f'{name}/{j}'
                                if j!=slot and last['plain'][j]!=ans and now['plain'][j]==ans:
                                    recovery[ref]={m:[last[m][j],now[m][j],ans] for m in raw}
                                a,b,c=last['when'][j],trial[j],now['when'][j]
                                if j in differing:
                                    count['activated']+=1
                                    if a==ans:
                                        count['candidateDamage']+=1
                                        count['prevented']+=int(c==ans)
                                    elif b==ans:
                                        count['candidateRecovery']+=1
                                        count['blocked']+=int(c!=ans)
                                if b!=c:
                                    count['newError']+=int(b==ans)
                                    count['rescued']+=int(c==ans)
                                if j in differing or b!=c:
                                    effects[ref]=dict(prior=a,candidate=b,final=c,gold=ans,slot=slot)
                            changed.append(slot)
                        else:
                            assert row['proposal'] is None and not row['trigger']
                        last=now
                    for m in raw:
                        totals[m]['perfect']+=int(m not in failed)
        for m,c in totals.items():
            assert c==Counter(report['cells'][tag][m]),(tag,m,c,report['cells'][tag][m])
            assert report['damage'][tag+'-'+m]==sorted(damage[m])
    assert len(checked)==3456 and set(rows)==checked
    assert recovery==report['recoveries'] and effects==report['effects']
    failed=False
    counts=0
    for tag in groups:
        p=report['cells'][tag]
        q=p['when']
        counts+=q['calls']
        if q['lost'] or q['blocked'] or q['perfect']<p['always']['perfect']:
            failed=True
        if tag.endswith('a') and q['damage']>=p['plain']['damage']:
            failed=True
    assert report['passes']==(not failed and counts<1152)
    print('Confirmed 10368 steps, proposals, recoveries, errors and criteria.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(*map(Path,sys.argv[1:])) if len(sys.argv)>1 else audit(HERE/'results')
