"""Locked T1210b scoring. No training or numerical libraries imported."""
import argparse,json,math,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
EX=HERE.parent/'exclusion_1203'
REF=EX/'results'
METHODS=('exclude','constant','half','reverse','cue')
sys.path.insert(0,str(EX))
from schedule import schedule,SEEDS
sys.path.insert(0,str(HERE.parent/'pairing_1202'))
from score import read,old,probe,answer
STORE=HERE/'results'


def training(root,seed):
    base=read(REF/f'{seed}-exclude-s96/train.json');shared=base['finish'][0];start=old(base['old']);assert sum(start)==16
    check=read(root/f'{seed}-check/check.json');assert check['seed']==seed and check['shared']==shared
    steps=json.loads(json.dumps(schedule(seed)));seen={tuple(r[0][1]) for r in steps};assert len(seen)==8
    record={}
    for arm in ('constant','cue'):
        stages=[];previous=last=None
        for n in (24,48,72,96):
            block=read(root/f'{seed}-{arm}-s{n}/train.json')
            assert (block['seed'],block['arm'],block['start'],block['end'],block['shared'])==(seed,arm,n-24,n,shared)
            if previous:assert block['begin']==previous
            previous=block['finish'];rows=block['records'];assert len(rows)==24
            for i,r in enumerate(rows,n-24):
                assert r['step']==i+1 and r['rows']==steps[i]
                if last:assert last==r['before']
                last=r['after'];assert math.isfinite(r['norm']) and math.isfinite(r['loss'])
            stages.append(dict(end=n,loss=sum(r['loss'] for r in rows)/24,grad=sum(r['norm'] for r in rows)/24,
                        same=sum(answer(r['scores'][0][1])==answer(r['scores'][1][1]) for r in rows),
                        alpha={str(c):[r['alpha'][0][0] for r in rows if r['rows'][0][1][2]==c] for c in (34,35)}))
        record[arm]=dict(stages=stages,gate=last)
    return dict(shared=shared,after=sum(start),offlineDamage=0,arms=record),seen


def geometry(root,seed,arm,cue,train,seen):
    trace=read(root/f'{seed}-{arm}-c{cue}/trace.json.gz');items={};weights=[]
    if arm!='half':assert trace['gate']==train['arms']['constant' if arm=='constant' else 'cue']['gate']
    for batch in trace['batches']:
        for r in batch['rows']:
            s=tuple(r['question']);weights.append(r['alpha']);assert 0<=r['alpha']<=1
            vectors=r['vectors'];assert set(vectors)=={'2','4'}
            for j in range(3):
                q=tuple(r['queries'][j]);key=s,q
                for layer,v in vectors.items():
                    a,b=v['write'],v['read'][j]
                    assert len(a)==len(b)==64 and all(1.599<math.hypot(*x)<1.601 for x in (a,b))
                    cos=math.fsum(x*y for x,y in zip(a,b))/(math.hypot(*a)*math.hypot(*b))
                    oldcos=items.setdefault((layer,key),cos);assert abs(oldcos-cos)<1e-5
                    if j==0:assert cos>1-1e-7
    assert max(weights)-min(weights)<1e-6
    layers={}
    for layer in ('2','4'):
        gaps=[]
        for q in sorted({key[1] for l,key in items}-seen):
            entries={s[cue-34]==q[cue-34]:v for (l,(s,x)),v in items.items() if l==layer and q==x and s!=q}
            gaps.append(dict(query=list(q),related=entries[True],other=entries[False],delta=entries[True]-entries[False]))
        assert len(gaps)==12
        layers[layer]=dict(rows=gaps,mean=sum(r['delta'] for r in gaps)/12,positive=sum(r['delta']>0 for r in gaps))
    return dict(alpha=sum(weights)/64,layers=layers,gate=trace['gate'])


def correct(row):return row['related']==row['receipt']!=row['other']


def group(cases,opposite,seen):
    for k,(r,u) in enumerate(zip(cases,opposite,strict=True)):
        q=r['query'];y=r['receipt'];assert q[:2]==u['query'][:2] and q[2]+u['query'][2]==69 and y==u['receipt']==k%4
        assert [s[:2] for s in r['supports']]==[s[:2] for s in reversed(u['supports'])]
        r['held']=tuple(q) not in seen;r['wrong']=[u['other'],u['related']]
        r['mismatch']=[[v['receipt'],v['related'],v['other']] for v in cases[k-y:k-y+4] if v['receipt']!=y]
        assert len(r['mismatch'])==3
    result={}
    for name,held in [('held',True),('trained',False)]:
        subset=[r for r in cases if r['held']==held];assert len(subset)==(48 if held else 16)
        total=lambda fn:sum(fn(r) for r in subset)
        result[name]=dict(n=len(subset),joint=total(correct),related=total(lambda r:r['related']==r['receipt']),
            repeat=total(lambda r:r['other']==r['receipt']),wrong=total(lambda r:r['wrong'][0]==r['receipt']!=r['wrong'][1]),
            mismatch=total(lambda r:sum(a==r['receipt']!=b for y,a,b in r['mismatch'])),
            different=total(lambda r:r['related']!=r['other']),same=total(lambda r:r['same']==r['receipt']),
            frozen=0)
    return result


def compare(arm,ref):
    new=lost=0
    for r,s in zip(arm['cases'],ref['cases'],strict=True):
        assert all(r[k]==s[k] for k in ('query','receipt','supports','held'))
        if r['held']:
            new+=correct(r) and not correct(s);lost+=correct(s) and not correct(r)
    assert new-lost==arm['held']['joint']-ref['held']['joint']
    return dict(added=new,lost=lost,net=new-lost)


def criteria(arm,damage,both):
    h=arm['held'];j=h['joint']
    return dict(transfer=j>=24,frozen=j-h['frozen']>=5,wrong=j-h['wrong']>=5,mismatch=3*(j-5)>=h['mismatch'],
                selective=h['related']-h['repeat']>=15,same=h['same']+arm['trained']['same']>=39,
                both=both>=12,offline=damage==0,online=arm['damage']<=51,
                controls=all(v['net']>=5 for v in arm['comparisons'].values()))


def evaluate(root):
    results={}
    for seed in SEEDS:
        train,seen=training(root,seed);methods={}
        for i,m in enumerate(METHODS):
            blocks={}
            for c in (34,35):
                report=probe(REF if m=='exclude' else root,seed,m,c,train);assert report['writes']==64 and report['metrics']['frozen']['joint']==0
                blocks[str(c)]={k:report[k] for k in ('cases','writes','bytes','maxDiff','damage','answerChanges')}
                if m!='exclude':blocks[str(c)]['geometry']=geometry(root,seed,m,c,train,seen)
            a,b=[v['cases'] for v in blocks.values()]
            for c,other in [('34',b),('35',a)]:blocks[c].update(group(blocks[c]['cases'],other,seen))
            assert all(r['held']==u['held'] for r,u in zip(a,b,strict=True))
            both=sum(r['held'] and correct(r) and correct(u) for r,u in zip(a,b))
            for c,v in blocks.items():
                v['comparisons']={prior:compare(v,methods[prior]['cues'][c]) for prior in (METHODS[:-1] if m=='cue' else ())}
                if m=='cue':
                    v['gates']=criteria(v,train['offlineDamage'],both)
                    g=v['geometry'];v['gates']['alpha']=g['alpha']>=.60 if c=='34' else g['alpha']<=.40
                    for k,z in g['layers'].items():v['gates']['layer'+k]=z['mean']>=.05 and z['positive']>=9
            methods[m]=dict(cues=blocks,both=both)
        results[str(seed)]=dict(training=train,methods=methods)
        for c in ('34','35'):
            def weight(k):return methods[k]['cues'][c]['geometry']['alpha']
            assert weight('half')==.5 and abs(weight('cue')+weight('reverse')-1)<1e-6
        assert abs(methods['constant']['cues']['34']['geometry']['alpha']-methods['constant']['cues']['35']['geometry']['alpha'])<1e-6
    gates=[v['gates'] for g in results.values() for v in g['methods']['cue']['cues'].values()]
    structural={'alpha','layer2','layer4'}
    return dict(results=results,decision=dict(structure=all(d[k] for d in gates for k in structural),
                  behavior=all(v for d in gates for k,v in d.items() if k not in structural),passed=all(all(d.values()) for d in gates)))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',nargs='?',type=Path,default=STORE)
    print(json.dumps(evaluate(parser.parse_args().root),indent=2,sort_keys=True,allow_nan=False))
