"""Score exact training pairs, changed support and held questions separately."""
from pathlib import Path
import sys,json,gzip,math,statistics
HERE=Path(__file__).resolve().parent
CTX=HERE.parent/'context_1217/results'
TR=HERE.parent/'projection_1212/results'
sys.path.insert(0,str(HERE.parent/'exclusion_1203'))
from schedule import schedule


def read(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def top(x):
    assert len(x)==4 and all(map(math.isfinite,x))
    return x.index(max(x))


def score(root):
    stats={};rows={};prior=read(CTX/'score.json')['results']
    for seed in (282000,283000):
        steps=schedule(seed);seen={tuple(r[0][1]) for r in steps}
        for arm in ('cue','constant'):
            for cue in (34,35):
                if (HERE/'STOP').exists() or (root/'STOP').exists():raise SystemExit('STOP')
                src=f'{seed}-{arm}-c{cue}/trace.json.gz';a=read(root/src);old=read(CTX/src)
                assert 0<=a['gap']<=1e-4 and all(a[k]==old[k] for k in ('seed','arm','cue','projection','shared','gate'))
                for name,field,lab in [('on','after',arm),('off','disabled',arm+'Off')]:
                    key=f'{seed}-{lab}-c{cue}';base=prior[str(seed)]['methods'][lab][str(cue)]
                    store={};acc={};traces={}
                    def record(kind,q,y,s,b,z):
                        tag='R' if s[cue-34]==q[cue-34] else 'U'
                        item=store.setdefault((kind,tuple(q),y),{});assert tag not in item
                        item[tag]=(s,b,z)
                    for r in a['rows']:
                        for q,b,z in zip(r['questions'],r['before'],r[name]['scores'],strict=True):
                            record('exact',q,r['y'],r['source'],b,z)
                    for batch in old['batches']:
                        for r in batch['rows']:
                            for i in (1,2):
                                q=r['queries'][i];kind='changed' if tuple(q) in seen else 'held'
                                record(kind,q,r['receipt'],r['question'],r['frozen'][i],r[field][i])
                    for (kind,q,y),pair in sorted(store.items()):
                        p,b,z=pair['R'];u,f,v=pair['U']
                        assert top(b)==top(f) and max(abs(x-w) for x,w in zip(b,f))<1e-4
                        j=top(b);x=top(z);w=top(v)
                        gap=b[j]-b[y];change=(z[y]-b[y])-(z[j]-b[j])
                        traces.setdefault(kind,[]).append(dict(key=[*q,y],positive=p,negative=u,prior=j,
                            r=x,u=w,gap=gap,change=change,miss=j!=y,short=j!=y and 0<change<gap,
                            other=j!=y and change>=gap and x!=y,flat=j!=y and change<=0,
                            retained=j==y==w,repeated=w==y,adopted=x==y,passed=x==y!=w))
                    for group,n in [('exact',16),('changed',16),('held',48)]:
                        d=traces[group];assert len(d)==n
                        g={k:sum(r[k] for r in d) for k in ['miss','short','other','flat','retained','repeated','adopted','passed']}
                        assert g['miss']==3*n//4
                        for k in ('gap','change'):g[k]=statistics.median(r[k] for r in d if r['miss'])
                        if group!='exact':
                            v=base['trained' if group=='changed' else 'held']
                            assert [g[k] for k in ('adopted','repeated','passed')]==[v[k] for k in ('related','repeat','joint')]
                        acc[group]=g
                    stats[key]=acc;rows[key]=traces
    decision={}
    for arm in ('cue','cueOff','constant','constantOff'):
        v=[x for k,x in stats.items() if '-'+arm+'-' in k]
        fail=[x['exact'] for x in v if x['exact']['passed']<8]
        decision[arm]=dict(fail=len(fail),transfer=not fail and any(x['held']['passed']<24 for x in v),
                           lag=bool(fail) and all(g['miss'] and 4*g['short']>=3*g['miss'] for g in fail))
    return dict(stats=stats,rows=rows,decision=decision)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    print(json.dumps(score(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results'),allow_nan=False,sort_keys=True))
