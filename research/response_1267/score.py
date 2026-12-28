"""Compare one interleaved model with its two archived single-environment controls."""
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
    base='fresh_1263'
    tables=archive('pool_1264','fit.json')['curve']['24']
    prior_joint=archive('interleave_1265','decisions.json.gz')
    reference=archive(base,'decisions.json.gz')
    rows={}
    for seed,cue in product((282000,283000),(34,35)):
        doc=read(features/f'{seed}-c{cue}.json.gz')
        assert doc['seed']==seed and doc['cue']==cue and len(doc['rows'])==8
        assert doc['historyBytes']==72 and doc['personalBytes']==131072 and doc['keyGap']<=1e-6
        arms=[archive(base,f'{seed}-c{cue}-b{b}.json.gz')['branches']['early'] for b in range(2)]
        a,b=[arm['questions'] for arm in arms]
        assert doc['questions']==a[:2]+b[:2]+a[2:8]+b[2:8]+a[8:]
        for arm in arms:
            assert all(doc[k]==arm[k] for k in ('identity','projection','extra','personalBytes'))
        questions=doc['questions']
        for j,entry in enumerate(doc['rows']):
            assert len(entry['steps'])==18 and all(entry['initial']==arm['rows'][j]['initial'] for arm in arms)
            labels=[None]*12
            order=[]
            revised=[]
            for step,e in enumerate(entry['steps'],1):
                key=f'{seed}-{cue}-{j}-{step:02}'
                side=(step-1)%2
                slot=e['item']
                source=arms[side]['rows'][j]['steps'][(step-1)//2]
                assert e['receipt']==source['receipt'] and slot==6*side+source['item']
                if step==1:
                    assert all(e[k]==source[k] for k in ('pre','prepared','native'))
                assert (slot in order)==(step>12) and labels[slot]!=e['receipt'] and slot not in revised
                labels[slot]=e['receipt']
                obs=e['read']
                assert obs['state']==e['end']!=e['prepared']
                assert len(obs['coverage'])==len(obs['rank'])==len(obs['score'])==32
                assert obs['gaps'][0]<=1e-6 and obs['gaps'][1]<1e-4 and obs['gaps'][2]<=1e-6
                opened=[sum(v)>1.98 for v in obs['coverage']]
                history=[questions[4+i] for i in order+[slot]]
                active=[on and q in history for q,on in zip(questions,opened,strict=True)]
                raw=[top(v) for v in obs['score'][4:16]]
                pred=[v if active[i+4] else None for i,v in enumerate(raw)]
                old=[v.index(max(v)) for v in obs['rank'][16:]]
                assert set(e['constraint'])=={'m2.','m4.'}
                assert all(d['base']>0 and d['step']>=0 and d['replace']>=0 for d in e['constraint'].values())
                assert bool(e['projection'])==(step>12)
                if step>12:
                    for detail in e['projection'].values():
                        assert detail['den']>0 and detail['after']<=max(1e-6,detail['before']*1e-4)
                if step<=12:
                    order.append(slot)
                pool=sorted((tuple(questions[4+i]),pred[i]) for i in order if pred[i] is not None)
                assert not any(x[:2]==tuple(q[:2]) for x,_ in pool for q in questions[:4])
                answers=[select(tuple(q),pool,tables[str(q[2])]['winners']) for q in questions[:4]]
                direct=[missing(pred[i:i+3]) for i in range(0,12,3)]
                gold=[missing(labels[i:i+3]) for i in range(0,12,3)]
                ref=[]
                ref_a=[]
                for env,local in enumerate(((step+1)//2,step//2)):
                    if local==0:
                        ref.extend([None]*6)
                        ref_a.extend([None]*2)
                        continue
                    r=reference[f'{seed}-{cue}-{j+env*8:02}-{local}']
                    assert r['labels']==labels[6*env:6*env+6]
                    u=r['arms']['early']
                    assert u['old']==[i%4 for i in range(16)] and u['pred']==r['labels']
                    assert u['active']==[False]*2+[v is not None for v in r['labels']]+[False]*16
                    ref.extend(u['pred'])
                    ref_a.extend(u['targets'])
                assert ref==labels and ref_a==gold
                prior=prior_joint[key]
                assert prior['slot']==slot and prior['labels']==labels and prior['gold']==gold
                oldPred=[v if i in order else None for i,v in enumerate(prior['pred'])]
                assert prior['old']==[i%4 for i in range(16)]
                assert all(prior['active'][i+4] for i in order)
                rows[key]=dict(slot=slot,labels=labels.copy(),revised=revised.copy(),
                    constraint=e['constraint'],opened=opened,baseline=oldPred,oldAnswers=prior['answers'],raw=raw,pred=pred,active=active,old=old,answers=answers,
                    direct=direct,gold=gold,ref=ref,refAnswers=ref_a,state=e['end'])
                if step>12:
                    revised.append(slot)
    assert len(rows)==576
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
    v['refDiff']=sum(x!=y for x,y in zip(r['ref']+r['refAnswers'],r['pred']+r['answers'],strict=True))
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
        for g in ('all',seed,cue,seed+'-'+cue,'teach' if step<=12 else 'revise','s'+s):
            groups[g].update(v)
            if errors:
                bad[g].add(episode)
        if errors:
            first.setdefault(episode,key)
            events[key]=dict(errors=errors)
    for g,v in groups.items():
        stages=1 if g.startswith('s') else 12 if g=='teach' else 6 if g=='revise' else 18
        v['perfect']=v['n']//stages-len(bad[g])
    v=groups['all']
    assert v['prior']==32*132 and v['revised']==32*15
    assert v['baseItem']==464 and v['baseTarget']==307
    behavior=v['perfect']==32 and v['itemFixed']>0 and v['targetFixed']>0 and not any(v[k] for k in ('damage','refDiff','itemLost','targetLost','errors'))
    stable=not any(v[k] for k in ('rankFail','residualFail','normFail'))
    peaks={}
    for site in ('m2.','m4.'):
        peaks[site]={}
        for metric in ('current','spill','relative','step','replace','condition'):
            samples=[(r['constraint'][site][metric],k) for k,r in rows.items() if r['constraint'][site][metric] is not None]
            peaks[site][metric]=list(max(samples)) if samples else None
    return dict(groups={k:dict(v) for k,v in groups.items()},events=events,first=first,behavior=behavior,stable=stable,peaks=peaks,keep=stable and behavior)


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
    print('Compared 32 paired histories',doc['keep'],doc['groups']['all'])
