"""Score saved training probes only. No weights, labels from evaluation, or model calls."""
import argparse,gzip,json,math
from pathlib import Path

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'
KEYS=[f'{s}-c{c}' for s in (282000,283000) for c in (34,35)]
LAYERS=('2','4')


def read(root,key):
    return json.loads(gzip.decompress((root/key/'trace.json.gz').read_bytes()))


def diff(a,b):return [x-y for x,y in zip(a,b,strict=True)]


def dot(a,b):return math.fsum(x*y for x,y in zip(a,b,strict=True))


def summarize(r):
    g=r['original'];v=r['added'];n=math.hypot(*g);d=math.hypot(*v)
    assert n>0 and diff(r['connected'],g)==v and len(v)==64
    assert max(map(abs,diff(g,r['auxiliary'])))<=r['reconstructionError']<=1e-10
    errs=[]
    for check in r['checks']:
        u=check['direction'];a,b=check['samples']
        assert abs(math.hypot(*u)-1)<1e-12 and len(a)==len(b)==3
        deriv=[dot(x,u) for x in (g,r['connected'],v)]
        estimate=[x/2e-5 for x in diff(b,a)]
        assert estimate==check['estimate'] and max(map(abs,diff(check['analytic'],deriv)))<1e-12
        assert check['error']==max(map(abs,diff(estimate,check['analytic'])))<=1e-7
        errs.append(max(map(abs,diff(estimate,deriv))))
    assert len(errs)==2 and max(errs)<=1e-7
    return dict(base=n,added=d,cosine=dot(g,v)/(n*d) if d else None,
                singleGap=math.dist(r['single'],v),reconstruction=r['reconstructionError'],errors=errs)


def gate(d,n):return d>=1e-7 and d/n>=1e-5


def analyze(root):
    groups={};items=[]
    for key in KEYS:
        x=read(root,key);ts=x['trials'];assert [r['receipt'] for r in ts]==[0,1,2,3]
        assert key==f"{x['seed']}-c{x['cue']}" and x['old']>=15 and x['after']==[x['initial'],x['double']]
        for r in ts:
            for k in ('singleEvidence','doubleEvidence'):
                a,b=r[k];assert a==b
            a=r['singleEvidence'][0];f=r['timing'];state=a['forward']['state']
            assert a['loss']==r['loss'] and a['details']==r['details']
            assert f['future']==r['scores'] and state==f['futureState']!=f['changedState']
            assert f['offGrad'][0]==f['offGrad'][1] and f['firstError']<=1e-4
            assert [row[0] for row in f['changed']]==[row[0] for row in r['scores']]
        for layer in LAYERS:
            batch=[dict(step=r['step'],receipt=r['receipt'],**summarize(r['layers'][layer])) for r in ts]
            items.extend(batch);n=math.hypot(*(v['base'] for v in batch));d=math.hypot(*(v['added'] for v in batch))
            groups[key+'-m'+layer]=dict(base=n,added=d,ratio=d/n,passed=gate(d,n),batch=batch)
    return dict(groups=groups,passed=all(g['passed'] for g in groups.values()),
                maxDerivative=max(max(i['errors']) for i in items),maxReconstruction=max(i['reconstruction'] for i in items),
                maxSingleGap=max(i['singleGap'] for i in items))


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path,nargs='?',default=STORE)
    print(json.dumps(analyze(cli.parse_args().root),allow_nan=False,indent=2))
