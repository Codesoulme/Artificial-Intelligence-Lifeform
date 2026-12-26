"""Independent finite-domain recount. No model or primary scorer imports."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import gzip
import json
import math

HERE=Path(__file__).resolve().parent
STORE=HERE/'results'


def read(p):
    raw=p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def top(z):
    assert len(z)==4 and all(math.isfinite(v) for v in z)
    return max(range(4),key=lambda k:z[k])


def curve(root,seed,mode):
    base=read(root/f'{seed}-base/train.json')
    prev=base['finish']; steps=[];seen=set()
    for n in range(24,97,24):
        train=read(root/f'{seed}-{mode}-s{n}/train.json')
        assert train['begin']==prev
        prev=train['finish']
        for tick in train['records']:
            p,m,o=tick['rows']
            assert len(steps)+1==tick['step']
            assert (p[1]==m[1])==(mode=='paired') and p[2]==p[3]==m[2]!=m[3]
            assert o[0][2]==o[1][2]==32 and o[2:]==[o[0][1]-24,o[1][1]-24]
            for support,query,y,z in (p,m):
                assert support[2]==query[2]==p[1][2] and query[2] in (34,35)
                index=query[2]-34
                assert (support[index]==query[index])==(y==z)
                assert sorted(abs(x-v) for x,v in zip(support,query)) in ([0,0,1],[0,0,3])
                seen.add((tuple(support),tuple(query)))
            steps.append(tick['rows'])
    assert len(steps)==96
    return steps,seen,prev[0]


def counts(root,seed,method,cue,seen,shared):
    archive=read(root/f'{seed}-{method}-c{cue}/trace.json.gz')
    assert archive['shared']==shared
    streams={};damage=0
    for part in archive['batches']:
        for row in part['rows']:
            q=tuple(row['question']);y=row['receipt']
            assert q[2]==cue and (q,y) not in streams
            assert row['initial']!=row['updated']
            for target in row['queries'][1:3]:
                assert (q,tuple(target)) not in seen
            for i in range(16):
                assert row['queries'][3+i]==[16+i//4,24+i%4,32]
                damage+=int(top(row['frozen'][3+i])==i%4 and top(row['after'][3+i])!=i%4)
            streams[q,y]=row
    assert len(streams)==64
    data={}; details=[]; rule=0
    for kind in ('active','frozen','mismatch'):
        result=Counter()
        for i in range(16):
            q=(16+i//4,24+i%4,cue)
            a=(q[0],24+(q[1]-24+2)%4,cue)
            b=(16+(q[0]-16+2)%4,q[1],cue)
            if cue==35:a,b=b,a
            for y in range(4):
                def get(s,label,field):
                    row=streams[s,label];j=row['queries'].index(list(q))
                    return top(row[field][j])
                if kind=='active':
                    # A supplied structural reference for the accept/exclude decision only.
                    rule+=int(a[cue-34]==q[cue-34] and b[cue-34]!=q[cue-34])
                for v in range(4):
                    if (v!=y)!=(kind=='mismatch'):continue
                    self_answer,related,other=[get(s,v,'frozen' if kind=='frozen' else 'after') for s in (q,a,b)]
                    result['n']+=1
                    result['related']+=related==y
                    result['same']+=self_answer==y
                    result['repeat']+=other==y
                    result['varies']+=related!=other
                    result['joint']+=int(y==related and y!=other)
                    if kind=='active':
                        details.append(dict(query=list(q),receipt=y,same=self_answer,related=related,other=other,
                                            supports=[list(a),list(b)],frozen=get(q,v,'frozen')))
        result['selectivity']=(result['related']-result['repeat'])/result['n']
        data[kind]=dict(result)
    assert rule==64
    return data,details,damage


def verify(root,score):
    assert [r['seed'] for r in score]==[280000,281000]
    for report in score:
        seed=report['seed'];both=[]
        start=read(root/f'{seed}-base/train.json')
        assert report['check']==read(root/f'{seed}-base/check.json')
        assert report['initial']==start['finish'][0]
        for method in ('paired','mixed'):
            steps,seen,shared=curve(root,seed,method);both.append(steps)
            trained=report['training'][method]
            assert trained['shared']==shared
            last=read(root/f'{seed}-{method}-s96/train.json')
            before,after=([top(z)==i%4 for i,z in enumerate(block['old'])] for block in (start,last))
            assert len(before)==len(after)==16
            assert (sum(before),sum(after))==(trained['before'],trained['after'])
            assert sum(x and not y for x,y in zip(before,after))==trained['offlineDamage']
            for cue in (34,35):
                m,detail,damage=counts(root,seed,method,cue,seen,shared)
                expected=report['results'][str(cue)][method]
                assert (m,detail,damage)==(expected['metrics'],expected['cases'],expected['damage'])
                assert (expected['method'],expected['cue'],expected['writes'])==(method,cue,64)
                active=m['active']
                assert expected['checks']==dict(joint=active['joint']>=32,
                    selective=active['related']-active['repeat']>=20,
                    same=active['same']>=39,related=active['related']>=39,
                    retention=damage<=51 and trained['offlineDamage']==0 and trained['after']>=15)
                assert expected['absolute']==(active['joint']>=32 and active['same']>=39 and active['related']>=39
                    and active['related']-active['repeat']>=20 and damage<=51 and trained['offlineDamage']==0 and trained['after']>=15)
        a,b=both
        assert Counter(json.dumps(x) for s in a for x in s)==Counter(json.dumps(x) for s in b for x in s)
        assert all(s[0]==t[0] and s[2]==t[2] and s[1][2:]==t[1][2:] for s,t in zip(a,b,strict=True))
        for res in report['results'].values():
            diff=res['paired']['metrics']['active']['joint']-res['mixed']['metrics']['active']['joint']
            assert res['effect']==diff/64 and res['passed']==(diff>=7 and res['paired']['absolute'])
    print('Verified 384 optimization steps, 512 feedback branches and paired outcomes.')


def numeric(root):
    # Reconstruct the initially over-strict check and compare every pre-feedback
    # score, including repetitions of the same query at different batch indices.
    records={}
    # A reproduction directory can also contain unmerged part-* traces.
    for folder in sorted(root.glob('[0-9]*-c[0-9][0-9]')):
        data=read(folder/'trace.json.gz')
        rows=[r for b in data['batches'] for r in b['rows']]
        repeated={}; strict=0; max_gap=0.; baseline_gap=0.; labels=0
        for i,row in enumerate(rows):
            ref=rows[i-i%4]
            strict+=int(row['prediction']!=ref['prediction'] or row['frozen']!=ref['frozen'])
            for a,b in zip([row['prediction'],*row['frozen']],[ref['prediction'],*ref['frozen']],strict=True):
                max_gap=max(max_gap,max(abs(x-y) for x,y in zip(a,b,strict=True)))
                labels+=int(top(a)!=top(b))
            for question,z in zip(row['queries'],row['frozen'],strict=True):
                before=repeated.setdefault(tuple(question),z)
                baseline_gap=max(baseline_gap,max(abs(x-y) for x,y in zip(z,before,strict=True)))
                assert top(z)==top(before)
        assert labels==0 and max(max_gap,baseline_gap)<=1e-4
        records[folder.name]=dict(unequalRows=strict,acrossReceipts=max_gap,changedLabels=labels,
                                  acrossPositions=baseline_gap,scalar=max(v['diff'] for v in data['batches']))
    assert len(records)==8
    return records


def audit(root):
    patch=read(STORE/'correction.json')
    corrected=(HERE/'score.py').read_text(encoding='utf8')
    assert corrected.count(patch['new'])==1
    original=corrected.replace(patch['new'],patch['old'])
    assert sha256(original.encode()).hexdigest()==patch['original']
    assert numeric(root)==read(STORE/'numeric.json')
    for rel,digest in read(STORE/'sources.json').items():
        path=HERE.parents[1]/rel
        if not path.is_file() and rel.startswith('core/'):path=HERE.parents[1]/'github_core'/rel
        assert sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==digest, rel
    for rel,digest in read(STORE/'records.json').items():
        raw=(root/rel).read_bytes()
        if rel.endswith('.json'):raw=raw.replace(b'\r\n',b'\n')
        assert sha256(raw).hexdigest()==digest, rel
    score=read(STORE/'score.json');verify(root,score)
    for r in score:
        for cue,pair in r['results'].items():
            values=[pair[k]['metrics']['active']['joint'] for k in ('paired','mixed')]
            print(r['seed'],cue,'paired vs mixed',*values,'out of 64, pass',pair['passed'])


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',nargs='?',type=Path,default=STORE)
    audit(cli.parse_args().root)
