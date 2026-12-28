"""Score the frozen models in both layouts, keeping diagnostic interventions separate."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product
import sys
import time
import numpy as np
HOME=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME.parent))
from offset_1272 import stream
from split_1271.train import archive,read,digest,save,evidence

MODES=('main','observed','table','both')


def decide(q,x,values,active,labels,theta,coef,support):
    code=8*(q[:,2:3]-34)+(q[:,None,:]==x[None,:,:])@np.array([4,2,1])
    mask=np.broadcast_to(active,code.shape)
    scores=np.broadcast_to(values,(6,18,2,4))
    open_gate=(theta[code]>0)&mask
    selected=[np.where(row)[0].tolist() for row in open_gate]
    novel=mask&~support[code]
    seen=mask&support[code]
    result=dict(selected=selected,novel=novel.sum(1).tolist())
    for tag,keep in [('main',mask),('observed',seen),('table',mask),('both',seen)]:
        if tag in ('main','observed'):
            design,top,_=evidence((code,scores,keep),theta,True)
        else:
            one_hot=np.eye(4)[[0 if y is None else y for y in labels]]
            counts=(open_gate&keep).astype(float)@one_hot
            design=np.column_stack((np.ones(6),counts.sum(1),(counts**2).sum(1)))
            top=(theta[19]*counts+theta[20]*counts**2).argmax(1)
        result[tag]=[int(k) if v>0 else None for k,v in zip(top,design@coef,strict=True)]
    return result


def compare(features):
    fit=archive('reader_1269','fit.json')
    split=archive('split_1271','fit.json')
    support=np.array(fit['counts'])>0
    rules=stream.rules()
    rows={}
    for seed,cue in product((282000,283000),(34,35)):
        d=read(features/f'{seed}-c{cue}.json.gz')
        assert (d['seed'],d['cue'],d['historyBytes'],d['personalBytes'])==(seed,cue,108,131072)
        assert d['keyGap']<=1e-6 and len(d['rows'])==8
        assert d['rules']==list(map(list,rules))
        layouts=[stream.layout(e,cue) for e in range(3)]
        xyz=sum([z[:2] for z in layouts],[])+sum([z[2:] for z in layouts],[])
        assert d['questions']==xyz+[[i,j,32] for i in range(16,20) for j in range(24,28)]
        q=np.asarray(xyz[:6])
        x=np.asarray(xyz[6:])
        for j,ep in enumerate(d['rows']):
            assert len(ep['steps'])==36
            table={}
            for t,step in enumerate(ep['steps']):
                slot=stream.position(j,t)
                y=stream.feedback(j,slot,t,rules)
                assert slot==step['item'] and y==step['receipt']
                key=f'{seed}-{cue}-{j}-{t+1:02}'
                point=tuple(x[slot])
                assert (point in table)==(t>=18)
                if t>=18:
                    assert (table[point]==y)==(t<24)
                table[point]=y
                labels=[table.get(tuple(item)) for item in x]
                obs=step['read']
                assert obs['state']==step['end']
                assert all(a<=b for a,b in zip(obs['gaps'],[1e-6,1e-4,1e-6],strict=True))
                assert bool(step['projection'])==(t>=18)
                for data in (step['projection'] or {}).values():
                    assert data['den']>0 and data['after']<=max(1e-6,data['before']*1e-4)
                opened=np.array(obs['coverage']).sum(1)>1.98
                active=opened&np.array([tuple(k) in table for k in d['questions']])
                values=np.array(obs['score'][6:24])
                pred=[int(k) if a else None for k,a in zip(values.sum(1).argmax(1),active[6:24],strict=True)]
                old=np.array(obs['rank'][24:]).argmax(1).tolist()
                parts=[labels[i:i+3] for i in range(0,18,3)]
                gold=[6-sum(z) if None not in z and len(set(z))==3 else None for z in parts]
                r=rows[key]=dict(slot=slot,state=step['end'],labels=labels,old=old,opened=opened.tolist(),
                    active=active.tolist(),pred=pred,gold=gold,constraint=step['constraint'])
                for n in ('1','2'):
                    theta=np.asarray(fit['models']['joint'+n]['weights'])
                    coef=np.asarray(split['hard'+n]['full']['coef'])
                    r[n]=decide(q,x,values,active[6:24],labels,theta,coef,support)
    assert len(rows)==1152
    return rows


def score(rows):
    groups=defaultdict(Counter)
    first={}
    for k,r in sorted(rows.items()):
        seed,cue,j,t=k.split('-')
        v=Counter(steps=1)
        known=[a is not None for a in r['labels']]
        expected=[False]*6+known+[False]*16
        v['read']+=sum(known)
        v['item']+=sum(a!=b for a,b in zip(r['pred'],r['labels'],strict=True))
        v['old']+=sum(a!=i%4 for i,a in enumerate(r['old']))
        v['channel']+=sum(a!=b for a,b in zip(r['active'],expected,strict=True))
        v['falseOpen']+=sum(a and not b for a,b in zip(r['opened'],expected,strict=True))
        assert set(r['constraint'])=={'m2.','m4.'}
        for u in r['constraint'].values():
            v['rank']+=int(u['rank']!=sum(known))
            v['residual']+=int(max(u['current'],u['spill'])>1e-6)
            v['norm']+=int(u['relative']>1)
        fail=any(v[a] for a in ('item','old','channel','rank','residual','norm'))
        for i,g in enumerate(r['gold']):
            indices=range(i*3,i*3+3)
            truth={a for a in indices if r['active'][6+a]}
            kind='complete' if g is not None else 'incomplete' if not all(known[a] for a in indices) else 'conflict'
            v[kind]+=1
            for m in ('1','2'):
                z=r[m]
                picked=set(z['selected'][i])
                extra=len(picked-truth)
                skipped=len(truth-picked)
                v[m+'extra']+=extra
                v[m+'skipped']+=skipped
                v[m+'novel']+=int(z['novel'][i]>0)
                for tag in MODES:
                    v[m+tag]+=int(z[tag][i]!=g)
                a=z['main'][i]
                if a!=g:
                    v[m+('miss' if a is None else kind+'Wrong')]+=1
                    v[m+'withNovel']+=int(z['novel'][i]>0)
                fail=fail or bool(extra or skipped or a!=g)
        if t in ('24','36'):
            prev=rows[k[:-2]+'18']
            assert prev['labels']==r['labels'] and prev['gold']==r['gold']
            v['sameState']+=int(prev['state']==r['state'])
            v['returnChecks']+=1
            for tag in ('pred','old','1','2'):
                def answers(a):
                    return a[tag]['main'] if tag in ('1','2') else a[tag]
                v['changed']+=sum(a!=b for a,b in zip(answers(r),answers(prev),strict=True))
            fail=fail or bool(v['changed'])
        if fail:
            first.setdefault(k[:-3],k)
        v['badSteps']+=int(fail)
        for tag in ('all',cue,seed,seed+'-'+cue,'teach' if int(t)<=18 else 'repeat' if int(t)<=24 else 'conflictPhase' if int(t)<=30 else 'restore'):
            groups[tag].update(v)
    peaks={u:max(x[u] for r in rows.values() for x in r['constraint'].values()) for u in ('current','spill','relative')}
    return dict(groups={k:dict(v) for k,v in groups.items()},peaks=peaks,first=first,keep=not first)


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
    print('Checked 32 histories',doc['keep'],doc['groups']['all'])
