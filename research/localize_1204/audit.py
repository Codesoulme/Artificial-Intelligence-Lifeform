"""Independent T1204 recount, including symmetry across reversed source pairs."""
import argparse
from hashlib import sha256
import gzip,json,math
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'
PREV=HERE.parent/'exclusion_1203/results'


def load(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def best(v):
    assert len(v)==4 and all(map(math.isfinite,v))
    return max(range(4),key=v.__getitem__)


def compare(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for key in a:compare(a[key],b[key])
    elif isinstance(a,float):assert math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10)
    else:assert a==b


def validate(root,key,record):
    prior=load(PREV/key/'trace.json.gz');assert prior['shared']==record['shared']
    origin={(tuple(v['question']),v['receipt']):v for batch in prior['batches'] for v in batch['rows']}
    seed,method,tag=key.split('-');cue=int(tag[1:]);axis=cue-34
    seen=set()
    for n in (24,48,72,96):
        for v in load(PREV/f'{seed}-{method}-s{n}/train.json')['records']:
            for s,q,y,z in v['rows'][:2]:seen.add(tuple(q))
    assert len(seen)==8
    rows={};errors=[];swaps=[]
    for start in (0,4):
        block=load(root/f'{key}-p{start}/layers.json.gz');errors.extend(block['errors'])
        assert (block['start'],block['key'],block['shared'])==(start,key,prior['shared'])
        assert len(block['rows'])==32 and len(block['errors'])==2
        for r in block['rows']:
            q=tuple(r['query']);y=r['receipt'];a,b=map(tuple,r['supports']);swaps.extend(r['swap'])
            assert q[2]==a[2]==b[2]==int(cue) and (q,y) not in rows and len(r['swap'])==2
            assert a[axis]==q[axis] and b[1-axis]==q[1-axis]
            assert a[1-axis]==q[1-axis]^2 and b[axis]==q[axis]^2
            for s,x in ((a,'RR'),(b,'UU')):
                prev=origin[s,y];index=prev['queries'].index(list(q))
                assert r['states'][x]==prev['updated'] and r['states']['00']==prev['initial']
                for k,mode in [(x,'after'),('00','frozen')]:
                    answer=r['scores'][k];old=prev[mode][index]
                    assert best(answer)==best(old) and max(abs(i-j) for i,j in zip(answer,old))<=max(block['errors'])
            rows[q,y]=r
    assert max(errors)==record['maxDiff']<=.0001 and max(swaps)==record['swap']<=.0001
    assert len(rows)==64 and {y for q,y in rows}=={0,1,2,3}
    swap=str.maketrans('RU','UR')
    for ((x,z,c),y),r in rows.items():
        partner=rows[(x^2,z^2,c),y]
        assert partner['supports']==r['supports'][::-1]
        assert len(r['states'])==9 and all(partner['states'][k.translate(swap)]==v for k,v in r['states'].items())
        for layer,d in r['layers'].items():
            rev=partner['layers'][layer]
            assert d['content']==rev['content'] and d['written']==rev['written'][::-1] and d['receipt']==rev['receipt'][::-1]
            assert abs(d['written'][0]-d['written'][1])-1e-9<=d['content']<=sum(d['written'])+1e-9
            for j in range(2):
                for i,k in enumerate(v for v in range(4) if v!=y):
                    other=rows[(x,z,c),k]['layers'][layer]
                    ix=[v for v in range(4) if v!=k].index(y)
                    assert d['receipt'][j][i]==other['receipt'][j][ix]
    return rows,seen


def recount(rows):
    n=len(rows);terms={k:[] for k in ('related','other','total','interaction','second','fourth','secondOnly','fourthOnly')}
    changes=[];classification={}
    for r in rows:
        y=r['receipt'];m={k:(4*z[y]-sum(z))/3 for k,z in r['scores'].items()}
        related=m['RR']-m['00'];other=m['UU']-m['00'];delta=related-other
        changes.extend([abs(related),abs(other)])
        interaction=(m['RR']-m['RU'])-(m['UR']-m['UU'])
        second=m['RU']-m['UU']+interaction/2
        for k,v in dict(related=related,other=other,total=delta,interaction=interaction,second=second,
                        fourth=delta-second,secondOnly=m['R0']-m['U0'],fourthOnly=m['0R']-m['0U']).items():terms[k].append(v)
    for key,choices in dict(both='RRUU',second='R0U0',fourth='0R0U',off='0000',mixed='RUUR').items():
        a=b=joint=diff=0
        for r in rows:
            s=r['scores'];u=best(s[choices[:2]]);v=best(s[choices[2:]]);y=r['receipt']
            a+=u==y;b+=v==y;diff+=u!=v;joint+=u==y and v!=y
        classification[key]=dict(joint=joint,different=diff,related=a,repeat=b)
    layer_info={}
    for k,t in [('2','second'),('4','fourth')]:
        items=[r['layers'][k] for r in rows];dist=[x['content'] for x in items]
        den=[sum(sum(y) for y in x['receipt'])/6 for x in items]
        ratios=[a/b for a,b in zip(dist,den) if b];mid=median(ratios) if ratios else None
        nz=sum(x>1e-6 for x in dist)
        layer_info[k]=dict(distance=median(dist),receipt=median(den),ratio=mid,valid=len(ratios),nonzero=nz,
            written=median([w for row in items for w in row['written']]),
            content=len(ratios)==n and 10*nz>=9*n and mid>=.1,
            directional=median(terms[t])>=.01 and 4*sum(x>.0004 for x in terms[t])>=3*n)
    summary={}
    for k,x in terms.items():
        tol=.0008 if k=='interaction' else .0004
        plus=sum(z>tol for z in x);minus=sum(z< -tol for z in x)
        summary[k]=dict(median=median(x),absMedian=median(list(map(abs,x))),positive=plus,negative=minus,near=n-plus-minus)
    typical=median(changes)
    return dict(n=n,layers=layer_info,terms=summary,answers=classification,shift=typical,
                common=typical>=.01 and 10*summary['total']['absMedian']<typical)


def verify(root,report):
    assert set(report)=={f'{seed}-{arm}-c{c}' for seed in (282000,283000) for arm in ('full','exclude') for c in (34,35)}
    for key,record in report.items():
        rows,seen=validate(root,key,record)
        for group,n in [('held',48),('trained',16)]:
            subset=[r for (q,y),r in rows.items() if (q in seen)==(group=='trained')]
            assert len(subset)==n
            compare(recount(subset),record[group])


def audit(root):
    for path,digest in load(STORE/'sources.json').items():
        p=HERE.parents[1]/path
        if not p.is_file() and path.startswith('core/'):p=HERE.parents[1]/'github_core'/path
        raw=p.read_bytes()
        if p.suffix!='.gz':raw=raw.replace(b'\r\n',b'\n')
        assert sha256(raw).hexdigest()==digest,path
    for key,digest in load(STORE/'records.json').items():
        assert sha256((root/key/'layers.json.gz').read_bytes()).hexdigest()==digest,key
    report=load(STORE/'score.json');verify(root,report)
    for key,v in report.items():
        h=v['held'];print(key,'content ratios',*(round(h['layers'][k]['ratio'],5) for k in '24'),'common',h['common'])
    print('Verified 512 pairs, 4608 branch scores and reversed layer fingerprints.')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',nargs='?',type=Path,default=STORE)
    audit(cli.parse_args().root)
