"""Score T1268 paired changes against an explicit latest-receipt table."""
from collections import Counter,defaultdict
from pathlib import Path
from itertools import product
import sys
import time
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent))
from pool_1264.train import select,archive,read,digest,save


def top(pair):
    scores=[x+y for x,y in zip(*pair,strict=True)]
    assert len(scores)==4
    return scores.index(max(scores))


def missing(side):
    return 6-sum(side) if None not in side and len(set(side))==3 else None


def compare(features):
    from cycle_1268 import stream
    from fresh_1263.audit import reconstruct
    tables=archive('pool_1264','fit.json')['curve']['24']
    rules=stream.rules(reconstruct())
    rows={}
    meta={}
    for seed,cue in product((282000,283000),(34,35)):
        doc=read(features/f'{seed}-c{cue}.json.gz')
        assert doc['seed']==seed and doc['cue']==cue and len(doc['rows'])==8
        assert doc['historyBytes']==72 and doc['personalBytes']==131072 and doc['keyGap']<=1e-6
        assert doc['rules']==list(map(list,rules))
        a,b=stream.layout(0),stream.layout(1)
        questions=doc['questions']
        assert questions==a[:2]+b[:2]+a[2:]+b[2:]+[[i,j,32] for i in range(16,20) for j in range(24,28)]
        for j,entry in enumerate(doc['rows']):
            info=[doc[k] for k in ('identity','projection','extra')]+[entry['initial']]
            assert meta.setdefault(seed,info)==info and len(entry['steps'])==20
            labels=[None]*12
            history=[]
            table={}
            revised=set()
            for step,e in enumerate(entry['steps'],1):
                key=f'{seed}-{cue}-{j}-{step:02}'
                slot=stream.position(j,cue,step-1)
                expected=stream.feedback(j,slot,step-1,rules)
                assert e['item']==slot and e['receipt']==expected and labels[slot]!=expected
                x=tuple(questions[4+slot])
                assert (x in history)==(step>12)
                if step<=12:
                    history.append(x)
                labels[slot]=expected
                table[x]=e['receipt']
                obs=e['read']
                assert obs['state']==e['end']!=e['prepared']
                assert len(obs['coverage'])==len(obs['rank'])==len(obs['score'])==32
                assert obs['gaps'][0]<=1e-6 and obs['gaps'][1]<1e-4 and obs['gaps'][2]<=1e-6
                opened=[sum(v)>1.98 for v in obs['coverage']]
                active=[on and tuple(q) in history for q,on in zip(questions,opened,strict=True)]
                raw=[top(v) for v in obs['score'][4:16]]
                pred=[v if active[i+4] else None for i,v in enumerate(raw)]
                old=[v.index(max(v)) for v in obs['rank'][16:]]
                assert set(e['constraint'])=={'m2.','m4.'}
                assert all(d['base']>0 and d['step']>=0 and d['replace']>=0 for d in e['constraint'].values())
                assert bool(e['projection'])==(step>12)
                if step>12:
                    for detail in e['projection'].values():
                        assert detail['den']>0 and detail['after']<=max(1e-6,detail['before']*1e-4)
                pool=sorted((tuple(questions[4+i]),p) for i,p in enumerate(pred) if p is not None)
                def solve(bag):
                    return [select(tuple(q),bag,tables[str(q[2])]['winners']) for q in questions[:4]]
                answers=solve(pool)
                direct=[missing(pred[i:i+3]) for i in range(0,12,3)]
                gold=[missing(labels[i:i+3]) for i in range(0,12,3)]
                explicit=[table.get(tuple(q)) for q in questions[4:16]]
                reference=solve(sorted(table.items()))
                assert explicit==labels
                restore=None
                if step==18:
                    past=rows[key[:-2]+'12']
                    assert past['labels']==labels and past['gold']==gold
                    raw12=entry['steps'][11]['read']['score']
                    gap=max(abs(p-q0) for item in range(4,16) for l in range(2)
                            for p,q0 in zip(raw12[item][l],obs['score'][item][l],strict=True))
                    restore=dict(gap=gap,sameState=past['state']==e['end'],
                        changed=sum(a0!=b0 for a0,b0 in zip(past['pred']+past['answers'],pred+answers,strict=True)))
                assert len(e['pre'])==4
                rows[key]=dict(slot=slot,labels=labels.copy(),revised=sorted(revised-{slot}),
                    constraint=e['constraint'],opened=opened,baseline=explicit,oldAnswers=reference,
                    raw=raw,pred=pred,active=active,old=old,answers=answers,direct=direct,gold=gold,
                    state=e['end'],before=e['pre'].index(max(e['pre'])),restore=restore)
                if step>12:
                    revised.add(slot)
    assert len(rows)==640
    return rows


def assess(r,p):
    v=Counter(n=1)
    for d in r['constraint'].values():
        v['rankFail']+=int(d['rank']!=sum(y is not None for y in r['labels']))
        v['residualFail']+=int(max(d['current'],d['spill'])>1e-6)
        v['normFail']+=int(d['relative']>1)
    errors=[]
    slot=r['slot']
    for i,y in enumerate(r['labels']):
        if y is None:
            continue
        c=r['pred'][i]
        a0=r['baseline'][i]
        v.update(itemFixed=int(a0!=y==c),itemLost=int(a0==y!=c),baseItem=int(a0!=y))
        if c!=y:
            errors.append(f'item{i}')
            v['last' if i==slot else 'previous']+=1
            v['rawError']+=int(r['raw'][i]!=y)
            v['closedCorrect']+=int(r['raw'][i]==y)
            v['forgot']+=int(i in r['revised'])
        if i==slot:
            continue
        location='same' if slot//6==i//6 else 'other'
        a=p['pred'][i]
        v.update(prior=1,damage=int(a==y!=c),recovery=int(a!=y==c),persistent=int(a!=y and c!=y))
        v[location+'Prior']+=1
        v[location+'Wrong']+=int(c!=y)
        v[location+'Damage']+=int(a==y!=c)
        v[location+'Recovery']+=int(a!=y==c)
    v['revised']=len(r['revised'])
    for i,(g,y,z) in enumerate(zip(r['gold'],r['answers'],r['direct'],strict=True)):
        part=r['labels'][i*3:i*3+3]
        kind='incomplete' if None in part else 'conflict' if g is None else 'complete'
        a0=r['oldAnswers'][i]
        v.update(targetFixed=int(a0!=g==y),targetLost=int(a0==g!=y),baseTarget=int(a0!=g))
        v[kind]+=1
        v['selectionDiff']+=int(y!=z)
        v['directWrong']+=int(g!=z)
        if g!=y:
            errors.append(f'target{i}')
            v['miss' if y is None else kind+'Wrong']+=1
            v['sameTarget' if i//2==slot//6 else 'otherTarget']+=1
    for i,y in enumerate(r['old']):
        if y!=i%4:
            errors.append(f'old{i}')
            v['old']+=1
    for i,on in enumerate(r['active']):
        expected=4<=i<16 and r['labels'][i-4] is not None
        v['rawOpen']+=int(r['opened'][i] and not expected)
        v['rawClosed']+=int(not r['opened'][i] and expected)
        if on!=expected:
            errors.append(f'route{i}')
            v['open' if on else 'closed']+=1
    if p and p['labels'][slot] is not None:
        prior=p['labels'][slot]
        v.update(replacements=1,priorCorrect=int(p['pred'][slot]==prior),
                 preOld=int(r['before']==prior),preNew=int(r['before']==r['labels'][slot]))
    if r['restore']:
        v.update(cycles=1,drift=r['restore']['changed'],sameState=int(r['restore']['sameState']))
    v['errors']=len(errors)
    return v,errors


def score(rows):
    groups=defaultdict(Counter)
    bad=defaultdict(set)
    events={}
    first={}
    for key,r in sorted(rows.items()):
        seed,cue,j,s=key.split('-')
        episode=key[:-3]
        step=int(s)
        p=rows[episode+f'-{step-1:02}'] if step>1 else None
        v,errors=assess(r,p)
        categories=['all',seed,cue,seed+'-'+cue,'teach' if step<=12 else 'revise','s'+s,'A' if int(j)<4 else 'B']
        if step>12:
            categories.append(('swap','conflict','restore','other')[(step-13)//2])
        for g in categories:
            groups[g].update(v)
            if errors:
                bad[g].add(episode)
        if errors:
            first.setdefault(episode,key)
            events[key]=dict(errors=errors)
    for g,v in groups.items():
        stages=1 if g[0]=='s' and g[1:].isdigit() else {'teach':12,'revise':8,'swap':2,'conflict':2,'restore':2,'other':2}.get(g,20)
        v['perfect']=v['n']//stages-len(bad[g])
    v=groups['all']
    assert v['prior']==32*154 and v['revised']==32*10 and v['replacements']==256 and v['cycles']==32
    behavior=v['perfect']==32 and not any(v[k] for k in ('drift','damage','itemLost','targetLost','errors'))
    gap=max((r['restore']['gap'],key) for key,r in rows.items() if r['restore'])
    stable=not any(v[k] for k in ('rankFail','residualFail','normFail'))
    peaks={}
    for site in ('m2.','m4.'):
        peaks[site]={}
        for metric in ('current','spill','relative','step','replace','condition'):
            samples=[(r['constraint'][site][metric],k) for k,r in rows.items() if r['constraint'][site][metric] is not None]
            peaks[site][metric]=list(max(samples)) if samples else None
    return dict(groups={k:dict(v) for k,v in groups.items()},events=events,first=first,behavior=behavior,stable=stable,peaks=peaks,returnGap=list(gap),keep=stable and behavior)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    rows=compare(Path(sys.argv[2]) if len(sys.argv)>2 else HOME/'results')
    doc=score(rows)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        base=HOME/'results'
        assert doc==read(base/'score.json') and rows==read(base/'decisions.json.gz')
        assert all(digest(base/k)==v for k,v in read(base/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'score.json',doc)
        save(root,'decisions.json.gz',rows)
        save(root,'timing.json',dict(ns=duration))
    print('Checked 32 cycles',doc['keep'],doc['groups']['all'])
