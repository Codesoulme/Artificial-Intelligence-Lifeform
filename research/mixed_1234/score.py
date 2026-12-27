"""Score mixed T1234 histories against the frozen readouts and refusal policy."""
import math,sys,runpy,random,json
from itertools import permutations
from pathlib import Path
HERE=Path(__file__).resolve().parent
ref=runpy.run_path(str(HERE.parent/'residual_1232/score.py'))
load,digest,winner,decode,measure,ARMS=(ref[k] for k in ('load','digest','winner','decode','measure','ARMS'))
select=runpy.run_path(str(HERE.parent/'abstain_1233/decision.py'))['select']


def pairs():
    a=list(permutations(range(4),3));b=a.copy();rng=random.Random(123400)
    old=ref['prev']['pairs']()
    while True:
        rng.shuffle(b)
        if all(y not in (x,tuple((v+1)%4 for v in x),z) for (x,z),y in zip(old,b,strict=True)):
            return list(zip(a,b))


def score_row(r,mode,cue,number,labels,fit):
    s=r['steps'][-1];a,active=decode(r);targets=[]
    for j in range(24):
        x,y=r['scores32']['whiten'][j];z=[u+v for u,v in zip(x,y,strict=True)]
        if active[j]:a['shifted'][j]=winner(z[-1:]+z[:-1])
        if j>=8:assert winner(s['before'][j])==j%4
        if j>=2:continue
        gap,actions=select(s['rank'][j],bool(s['scope'][j]),active[j],s['value'][j])
        raw,p=actions['always'];answer,q=actions['gap'];assert raw==a['original'][j]
        y=6-sum(labels[3*j:3*j+3]) if mode[j]=='U' else None
        targets.append(dict(raw=raw,answer=answer,gap=gap,truth=y,p=p,q=q))
    return dict(first=cue,mode=mode,number=number,labels=labels,fit=fit,state=s['updated'],choices=a,
                active=active,targets=targets)


def summarize(rows):
    d=measure(rows);assert len(rows)==24
    d['miss']=sum(not a for r in rows for a in r['active'][2:8])
    d['falseOpen']=sum(a for r in rows for a in r['active'][:2]+r['active'][8:])
    d['oldErrors']=sum(a!=j%4 for r in rows for j,a in enumerate(r['choices']['whiten'][8:]))
    d['ambiguity']=sum(p['truth'] is None for r in rows for p in r['targets'])
    for field,probs in [('raw','p'),('answer','q')]:
        out=[p for r in rows for p in r['targets'] if p['truth'] is None]
        assert len(out)==d['ambiguity']
        d[field]=dict(success=sum(all(p[field]==p['truth'] for p in r['targets'] if p['truth'] is not None) for r in rows),
                      issued=sum(p[field] is not None for p in out),
                      brier=sum(.75+sum((v-.25)**2 for v in p[probs]) for p in out)/len(out) if out else None)
    return d


def evaluate(root):
    prior=load(HERE.parent/'variation_1231/results/score.json');pairs34=pairs()
    doc={};steps=0;allrows=[]
    for seed in ('282000','283000'):
        identity=prior[seed]['identity'];rows=[];prefix={};blind={};slots={};different=0;maximum=0.;extra=None;tech=[]
        tests=[[18,25,34],[18,25,35],[16,25,34],[19,25,34],[17,25,34],[18,27,35],[18,26,35],[18,24,35]]
        keys=set()
        for n in (24,48,72,96):
            for rec in load(HERE.parent/f'projection_1212/results/{seed}-cue-s{n}/train.json')['records']:
                keys.update(tuple(r[1]) for r in rec['rows'])
        assert len(keys)==24
        fit=[tuple(x) in keys for x in tests[2:]]
        keygap=gap=0.
        for cue in (34,35):
            for part in ((-1,0,8,16) if cue==34 else (0,8,16)):
                a=load(root/f'{seed}-c{cue}-p{part+1}/trace.json.gz')
                assert a['identity']==identity and (a['seed'],a['cue'],a['part'])==(int(seed),cue,part)
                assert a['inputs']==[list(x) for x in sorted(keys)]
                assert a['tests']==tests+[[16+i//4,24+i%4,32] for i in range(16)] and a['items']==tests[2:]
                if extra is None:extra=a['extra']
                keygap=max(keygap,a['keygap']);gap=max(gap,a['gap32'])
                assert extra==a['extra'] and max(gap,keygap,a['pinvGap'])<=1e-6
                for mode,b in zip(('disabled','UU') if part==-1 else ('UU','UD','DU'),a['batches'],strict=True):
                    order=[0,3,1,4,2,5] if cue==34 else [3,0,4,1,5,2]
                    assert b['mode']==mode and b['order']==order and len(b['rows'])==8
                    assert b['personalBytes']==131072 and b['gap']<=1e-4
                    for i,r in enumerate(b['rows']):
                        number=max(0,part)+i;u,v=pairs34[number];labels=list(u+v)
                        if mode=='UD':labels[5]=labels[3]
                        if mode=='DU':labels[2]=labels[0]
                        hist=();steps+=6
                        for j,s in zip(order,r['steps'],strict=True):
                            assert (j,labels[j])==(s['item'],s['receipt'])
                            initial=[s[k] for k in ('pre','raw','source')]
                            if mode!='disabled':
                                # The first scoring attempt also required bitwise identity across batch slots.
                                # Retain exact checks within each slot, hash all states, and report cross-slot drift.
                                assert slots.setdefault((hist,j,i),initial)==initial
                                reference=blind.setdefault((hist,j),initial)
                                if initial!=reference:
                                    different+=1
                                    for before,now in zip(reference,initial,strict=True):
                                        assert winner(before)==winner(now)
                                        maximum=max(maximum,max(abs(x-y) for x,y in zip(before,now,strict=True)))
                                    assert maximum<=1e-6
                            hist+=((j,labels[j]),)
                            if mode=='disabled':
                                assert s['before']==s['after'] and s['updated']==r['initial']
                                continue
                            assert prefix.setdefault(hist,s['updated'])==s['updated']
                        if part==-1:
                            if mode=='UU':tech.append(r)
                            continue
                        if mode=='UU' and part==0 and cue==34:assert tech[i]==r
                        rows.append(score_row(r,mode,cue,number,labels,fit))
        assert len(rows)==144
        groups={f'{c}-{m}':summarize([v for v in rows if (v['first'],v['mode'])==(c,m)]) for c in (34,35) for m in ('UU','UD','DU')}
        doc[seed]=dict(groups=groups,extra=extra,maxGap=gap,keygap=keygap,rows=rows,slotDiff=different,slotMax=maximum)
        allrows.extend(rows)
    assert steps==1920
    overall=measure(allrows);groups=[g for d in doc.values() for g in d['groups'].values()]
    for k,v in overall.items():
        v['worst']=min(min(g[k]['recall']) for g in groups)
        v['overlap']=[dict(n=len(z),right=sum(z)) for z in [[r['choices'][k][j+2]==y for r in allrows
                       for j,y in enumerate(r['labels']) if r['fit'][j]==flag] for flag in (True,False)]]
    m=overall['whiten']
    checks=dict(position=m['worst']>=22,damage=m['added']<=3,recovery=4*m['rescued']>=3*m['priorWrong'],
                shifted=m['right']-overall['shifted']['right']>=864,
                routing=all(g['miss']==g['falseOpen']==g['oldErrors']==0 for g in groups),
                transfer=min(g['raw']['success'] for g in groups)>=22)
    policy=dict(coverage=min(g['answer']['success'] for g in groups)>=22,
                risk=all(20*g['answer']['issued']<=g['ambiguity'] for g in groups),
                uncertainty=all(g['answer']['brier']<=.76 for g in groups if g['ambiguity']))
    return dict(steps=steps,seeds=doc,overall=overall,checks=checks,passed=all(checks.values()),policy=policy)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[2]) if len(sys.argv)>1 else HERE/'results'
    if len(sys.argv)==1:
        for k,v in load(root/'records.json').items():assert digest(root/k)==v,k
    doc=evaluate(root)
    if len(sys.argv)==1:assert doc==load(root/'score.json')
    else:
        dest=Path(sys.argv[1]);dest.mkdir()
        (dest/'score.json').write_bytes((json.dumps(doc,sort_keys=True,indent=2)+'\n').encode())
    print('Verified',doc['steps'],'steps. Readout passed',doc['passed'])
