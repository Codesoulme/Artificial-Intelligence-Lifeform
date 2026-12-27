"""Independent prefix-count proof. No model or enumerator imports."""
from pathlib import Path
from fractions import Fraction
from math import factorial,perm
import json,gzip,hashlib,sys

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'scope_1223'/'results'


def read(p):return json.loads(p.read_bytes())


def check():
    if any((d/'STOP').exists() for d in (HERE,HERE/'results',PREV,PREV.parent,HERE.parent)):
        raise SystemExit('STOP')


def validate_inputs(rows):
    src={(x['seed'],tuple(x['query']),x['y']):x for x in rows}
    assert len(rows)==len(src)==192
    for seed,offset in ((282000,0),(283000,2)):
        for cue in (34,35):
            check()
            k=f'{seed}-cue-c{cue}/trace.json.gz'
            buf=(PREV/k).read_bytes()
            assert hashlib.sha256(buf).hexdigest()==read(PREV/'records.json')[k]
            doc=json.loads(gzip.decompress(buf))
            for b in doc['batches']:
                for r in b['rows']:
                    a,z,c=r['question'];y=r['receipt']
                    q=(a^2,z,c) if cue==34 else (a,z^2,c)
                    assert c==cue and q in map(tuple,r['queries'])
                    if (q[1]-q[0])%4==offset:continue
                    actual=src.pop((seed,q,y))
                    idx=r['queries'].index(list(q))
                    f=(a-16) if c==34 else (z-24)
                    order=[f,min(f^1,f^3),max(f^1,f^3),f^2]
                    expected={j:r[j] for j in ('first','initial','updated')}
                    expected.update(seed=seed,source=r['question'],query=list(q),y=y,order=order,
                        scoped=r['scoped'][idx],off=r['forced'][idx],native=r['native'][idx],mask=r['mask'][idx])
                    assert actual==expected and actual['mask']==y!=actual['scoped']
    assert not src


def verify_prefixes(rows):
    observed=set()
    for r in rows:
        p=r['observed'];n=len(p)
        assert 1<=n<=3 and all(j in range(4) for j in p) and tuple(p) not in observed
        observed.add(tuple(p))
        for y in range(4):
            one=factorial(3-n) if len(set(p+[y]))==n+1 else 0
            assert r['unique'][y]==one and r['repeated'][y]==4**(3-n)-one
        for k in ('sameWitness','otherWitness'):
            w=r[k];assert w[:n]==p and len(w)==4 and all(j in range(4) for j in w)
            assert (w[3]==p[0])==(k=='sameWitness')
        assert (len(set(r['otherWitness']))==4)==(len(set(p))==n)
    assert len(observed)==4+16+64


def frac(a,b):
    if not b:return None
    z=Fraction(a,b)
    return [z.numerator,z.denominator]


def bound(n,u,r):
    # Only two kinds of visible histories: distinct replies or at least one duplicate.
    clear=perm(4,n);mixed=4**n-clear
    total=24*u+232*r
    any_count=4**(3-n)
    excluded=any_count*r
    unseen=factorial(3-n)*u+(any_count-factorial(3-n))*r
    clear_mass=n*excluded+(4-n)*unseen
    family=clear*max(factorial(4-n)*u,clear_mass-factorial(4-n)*u)+mixed*4*excluded
    target=clear*max(excluded,unseen)+mixed*excluded
    assert total==clear*clear_mass+mixed*4*excluded
    # If the prior favours repeated tables, groups with observed collisions can be safer.
    first=clear*clear_mass;loss=clear*excluded
    second=total-first;rest=mixed*excluded
    if first*rest<second*loss:first,second,loss,rest=second,first,rest,loss
    half=total//2
    minimum=(Fraction(loss*half,first) if first>=half else loss+Fraction(rest*(half-first),second))
    allowance=fault=0
    if 20*excluded<=clear_mass:allowance=clear*clear_mass;fault=clear*excluded
    def policy(coverage,error):return dict(coverage=frac(coverage,total),risk=frac(error,coverage),totalError=frac(error,total))
    return dict(weight=total,family=frac(family,total),target=frac(target,total),
        guaranteed=frac(total if not r else 0,total),ambiguousFamily=frac(clear*clear_mass if u and r else 0,total),
        bestHalf=frac(minimum,half),policies=dict(always=policy(total,4**n*excluded),
            untilRepeat=policy(clear*clear_mass,clear*excluded),risk05=policy(allowance,fault),never=policy(0,0)))


def verify(root):
    check()
    anchor=read(root/'anchors.json')
    validate_inputs(anchor);verify_prefixes(read(root/'prefixes.json'))
    doc=read(root/'summary.json')
    families={'balanced':(29,3),'uniform':(1,1),'unique':(1,0),'repeated':(0,1)}
    assert set(families)==set(doc['results'])
    for name,(u,r) in families.items():
        check()
        g=doc['results'][name];expected=[bound(n,u,r) for n in (1,2,3)]
        assert g['distinct']==expected and g['reask']==[expected[0]]*3,name
        w=dict(total=192*(6*u+58*r))
        for method in ('mask','off','scoped','native'):
            same=sum(a['y']==a[method] for a in anchor)
            w[method]=same*16*r+(192-same)*(2*u+14*r)
        assert g['replay']==w
    main=doc['results']['balanced']['distinct']
    verdict=dict(exclude=min(Fraction(*v['bestHalf']) for v in main)<=Fraction(5,100),
                 prediction=Fraction(*main[-1]['target'])-Fraction(*main[0]['target'])>=Fraction(10,100))
    assert doc['decision']==verdict
    return dict(anchors=len(anchor),prefixes=84,conditions=24,decision=verdict)


def digest(path):
    raw=path.read_bytes()
    return hashlib.sha256(raw if path.suffix=='.gz' else raw.replace(b'\r\n',b'\n')).hexdigest()


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=Path(sys.argv[2]) if len(sys.argv)>1 else HERE/'results'
    if len(sys.argv)==1:
        for name,h in read(root/'sources.json').items():assert digest(HERE.parents[1]/name)==h,name
        for name,h in read(root/'records.json').items():assert digest(root/name)==h,name
    result=verify(root)
    if len(sys.argv)>1:
        dest=Path(sys.argv[1]);dest.mkdir()
        (dest/'check.json').write_bytes((json.dumps(result,sort_keys=True)+'\n').encode())
    else:assert result==read(root/'check.json')
    print('Combinatorial audit passed',result)
