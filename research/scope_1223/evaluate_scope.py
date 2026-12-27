"""Score a mandatory four-way answer separately from an evidence-aware response."""
import json,gzip,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'exclusion_1203'))
from schedule import schedule,SEEDS
MODES=('scoped','anyTask','shifted','forced','native','ungated','gatedNative','frozen','selective','empty')


def read(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def collect(doc,seed,c):
    held={r[0][1] for r in schedule(seed)}
    rows=[r for b in doc['batches'] for r in b['rows']]
    assert len(rows)==64
    bank={};counts={m:dict(oldBefore=0,oldLost=0,cross=0,same=0) for m in MODES}
    triggered=early=0
    diagnostic=dict(value=0,task=0,crossTask=0,oldTask=0,crossMask=0,oldMask=0,unscopedCross=0)

    for r in rows:
        y=r['receipt'];s=r['question']
        diagnostic['value']+=r['value'][0].index(max(r['value'][0]))==y
        diagnostic['task']+=r['scope'][0]>.5
        diagnostic['crossTask']+=r['scope'][19]>.5
        diagnostic['oldTask']+=sum(x>.5 for x in r['scope'][3:19])
        diagnostic['crossMask']+=r['mask'][19]>=0
        diagnostic['oldMask']+=sum(x>=0 for x in r['mask'][3:19])
        diagnostic['unscopedCross']+=r['anyTask'][19]!=r['forced'][19]
        early+=r['empty'][0]!=-1
        triggered+=sum(sum(e)>1 for e in r['energy'][3:19])
        for m in MODES:
            v=counts[m];a=r[m]
            v['same']+=a[0]==y
            v['oldBefore']+=sum(z!=i%4 for i,z in enumerate(r['empty' if m in ('empty','selective') else 'frozen'][3:19]))
            v['oldLost']+=sum(z!=i%4 for i,z in enumerate(a[3:19]))
            v['cross']+=a[19]!=-1
        for i in (1,2,20,21):
            q=tuple(r['queries'][i])
            role='yes' if q[c-34]==s[c-34] else 'no'
            key=(q,y,i>=20)
            pair=bank.setdefault(key,{})
            assert role not in pair
            pair[role]=dict(source=s,scope=r['scope'][i],mask=r['mask'][i],energy=r['energy'][i],**{m:r[m][i] for m in MODES})
    cases=[]
    for (q,y,near),pair in sorted(bank.items()):
        if near and q not in held:continue
        cases.append(dict(query=q,receipt=y,kind='exact' if near else 'trained' if q in held else 'held',**pair))
    assert len(cases)==80
    for m in MODES:
        for k,n in [('exact',16),('trained',16),('held',48)]:
            a=[r for r in cases if r['kind']==k];assert len(a)==n
            pos=sum(r['yes'][m]==r['receipt'] for r in a)
            neg=sum(r['no'][m]==r['receipt'] for r in a)
            abstain=m in ('selective','empty')
            counts[m][k]=dict(adopt=pos,repeat=neg,unsupported=sum(r['no'][m]!=-1 for r in a),
                 joint=sum(r['yes'][m]==r['receipt'] and (r['no'][m]==-1 if abstain else r['no'][m]!=r['receipt']) for r in a))
    heldout=[r for r in cases if r['kind']=='held']
    diagnostic.update(excluded=sum(r['no']['mask']==r['receipt'] for r in heldout),
                      excludedAny=sum(r['no']['mask']>=0 for r in heldout),
                      falseMask=sum(r['yes']['mask']>=0 for r in heldout),
                      helped=sum(r['no']['forced']==r['receipt']!=r['no']['scoped'] for r in heldout),
                      harmed=sum(r['no']['forced']!=r['receipt']==r['no']['scoped'] for r in heldout))
    return dict(diagnostic=diagnostic,modes=counts,cases=cases,oldTrigger=triggered,early=early)


def evaluate(root):
    groups={};passed=True;signals=True
    for seed in SEEDS:
        runs={arm:{str(c):collect(read(root/f'{seed}-{arm}-c{c}/trace.json.gz'),seed,c) for c in (34,35)}
              for arm in ('cue','constant')}
        def table(c):
            return {(*r['query'][:2],r['receipt']):(r['yes']['scoped'],r['no']['scoped'])
                    for r in runs['cue'][str(c)]['cases'] if r['kind']=='held'}
        t={c:table(c) for c in (34,35)};assert t[34].keys()==t[35].keys()
        both=sum(all(t[c][q][0]==q[-1]!=t[c][q][1] for c in t) for q in t[34])
        for c in t:
            v=runs['cue'][str(c)];ms=v['modes'];a=ms['scoped'];s=ms['selective'];h=a['held'];n=h['joint']
            wrong=mismatch=0
            for (x,z,y) in t[c]:
                b,d=t[69-c][x,z,y];wrong+=d==y!=b
                for j in range(4):
                    if j!=y:
                        b,d=t[c][x,z,j];mismatch+=b==y!=d
            v.update(wrong=wrong,mismatch=mismatch)
            d=v['diagnostic']
            v['readable']=dict(value=d['value']>=58,task=d['task']>=58,cross=d['crossTask']<=6,
                old=d['oldTask']<=51,excluded=d['excluded']>=43,related=d['falseMask']<=5,
                crossMask=d['crossMask']<=6,oldMask=d['oldMask']<=51)
            signals=signals and all(v['readable'].values())
            v['gates']=dict(off=n>=ms['forced']['held']['joint']+5,shift=n>=ms['shifted']['held']['joint']+5,
                exact=a['exact']['joint']>=8,held=n>=24,native=n>=ms['native']['held']['joint']+5,
                fixed=n>=runs['constant'][str(c)]['modes']['scoped']['held']['joint']+5,
                frozen=n>=ms['frozen']['held']['joint']+5,wrong=n>=wrong+5,mismatch=3*(n-5)>=mismatch,
                net=h['adopt']-h['repeat']>=15,same=a['same']>=39,both=both>=12,
                selective=s['held']['joint']>=36,unsupported=s['held']['unsupported']<=5,
                cross=s['cross']<=6,early=v['early']<=6,offline=s['oldBefore']==a['oldBefore']==0,
                online=max(s['oldLost'],a['oldLost'])<=51,trigger=v['oldTrigger']<=51)
            passed=passed and all(v['gates'].values())
        groups[str(seed)]=dict(both=both,runs=runs)
    return dict(groups=groups,signals=signals,behavior=passed,passed=signals and passed)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    print(json.dumps(evaluate(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results'),allow_nan=False,sort_keys=True))
