"""Locked T1209 scoring. No training or numerical libraries imported."""
import argparse,json,math,sys
from pathlib import Path
from control import SEEDS,METHODS,HERE,EX,REF
sys.path.insert(0,str(EX))
from schedule import schedule
sys.path.insert(0,str(HERE.parent/'pairing_1202'))
from score import read,old,probe,answer
STORE=HERE/'results'


def training(root,seed):
    base=read(root/f'{seed}-base/train.json');check=read(root/f'{seed}-base/check.json');start=old(base['old'])
    assert base['seed']==check['seed']==seed and base['method']=='base' and base['end']==0
    assert sum(start)==check['old']>=15 and check['initial']==base['finish'][0]
    assert check['linked']==check['changed']
    steps=json.loads(json.dumps(schedule(seed)));summary={};seen=set()
    for method in METHODS:
        prev=base['finish'];curve=[]
        for n in (24,48,72,96):
            segment=read((REF if method=='exclude' else root)/f'{seed}-{method}-s{n}/train.json')
            assert (segment['seed'],segment['method'],segment['start'],segment['end'])==(seed,method,n-24,n)
            assert segment['begin']==prev and segment['sources']==(base['sources']['base'] if method=='exclude' else base['sources']) and len(segment['records'])==24
            prev=segment['finish'];counters=[0,0,0];loss=[]
            for j,r in enumerate(segment['records'],n-24):
                assert r['step']==j+1 and r['rows']==steps[j]
                assert math.isfinite(r['grad']) and math.isfinite(r['loss']);loss.append(r['loss'])
                for idx,(row,z) in enumerate(zip(r['rows'],r['prediction'],strict=True)):
                    if idx<2:seen.add(tuple(row[1]))
                    counters[idx]+=(answer(z)==row[2])!=(idx==1) if idx<2 else answer(z)==row[3]
            final=old(segment['old']);curve.append(dict(end=n,correct=counters,old=sum(final),loss=sum(loss)/24))
        summary[method]=dict(shared=prev[0],before=sum(start),after=sum(final),offlineDamage=sum(x and not y for x,y in zip(start,final)),curve=curve)
    assert len(seen)==8
    return summary,seen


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
                report=probe(REF if m=='exclude' else root,seed,m,c,train[m]);assert report['writes']==64 and report['metrics']['frozen']['joint']==0
                blocks[str(c)]={k:report[k] for k in ('cases','writes','bytes','maxDiff','damage','answerChanges')}
            a,b=[v['cases'] for v in blocks.values()]
            for c,other in [('34',b),('35',a)]:blocks[c].update(group(blocks[c]['cases'],other,seen))
            assert all(r['held']==u['held'] for r,u in zip(a,b,strict=True))
            both=sum(r['held'] and correct(r) and correct(u) for r,u in zip(a,b))
            for c,v in blocks.items():
                v['comparisons']={prior:compare(v,methods[prior]['cues'][c]) for prior in METHODS[:i]}
                v['gates']=criteria(v,train[m]['offlineDamage'],both)
            methods[m]=dict(cues=blocks,both=both)
        results[str(seed)]=dict(training=train,methods=methods)
    decision={m:all(all(v['gates'].values()) for seed in results.values() for v in seed['methods'][m]['cues'].values()) for m in METHODS[1:]}
    return dict(results=results,decision=decision)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',nargs='?',type=Path,default=STORE)
    print(json.dumps(evaluate(parser.parse_args().root),indent=2,sort_keys=True,allow_nan=False))
