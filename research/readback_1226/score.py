"""Decompose readback failures using only T1225 final-step traces."""
from pathlib import Path
from hashlib import sha256
import json,sys,gzip,itertools,math
HERE=Path(__file__).resolve().parent
REF=HERE.parent/'rank_1225/results'


def read(p):
    b=p.read_bytes()
    return json.loads(gzip.decompress(b) if p.suffix=='.gz' else b)


def stop():
    for d in (HERE,HERE/'results',HERE/'evidence',REF,REF.parent,HERE.parent):
        if (d/'STOP').exists():raise SystemExit('STOP')


def pick(z):
    assert all(map(math.isfinite,z)) and len(z)==4
    return z.index(max(z))


def extract():
    stop()
    book=read(REF/'records.json')
    def fetch(name):
        f=REF/name
        raw=f.read_bytes()
        assert sha256(raw if name.endswith('.gz') else raw.replace(b'\r\n',b'\n')).hexdigest()==book[name]
        return read(f)
    report=fetch('score.json')
    groups={}
    for sk,score in report.items():
        s,c=sk.split('-')
        pairs={tuple(p['labels']):p for p in score['pairs']}
        for i in (1,17,33,49):
            stop()
            d=fetch(f'{s}-c{c}-p{i}/trace.json.gz')
            assert d['tests'][:4]==[score['query'],*score['items']]
            for b in d['batches']:
                mode=b['mode'];key=sk+'-'+mode
                for r in b['rows']:
                    row=r['steps'][-1];ys=tuple(r['labels'])
                    assert pick(row['rank'][0])==pairs[ys]['choices']['three' if mode=='normal' else 'reverse']
                    energy=[sum(e)/2 for e in row['energy']]
                    native=list(map(pick,row['after']));actual=list(map(pick,row['rank']))
                    delta=[pick([v-u for u,v in zip(a,z)]) for a,z in zip(row['before'],row['after'])]
                    assert len(energy)==21 and all(0<=v<=1+1e-6 for v in energy)
                    groups.setdefault(key,[]).append(dict(state=row['updated'],ys=ys,e=energy,
                          native=native[1:4],actual=actual[1:4],delta=delta[1:4]))
    assert len(groups)==8
    for rows in groups.values():
        assert sorted(r['ys'] for r in rows)==list(itertools.product(range(4),repeat=3))
    return groups


def count(rows,cut):
    n=[0]*3;ok=[0]*3
    for r in rows:
        for j,e in enumerate(r['e'][1:4]):
            if e>cut:
                n[j]+=1;ok[j]+=r['delta'][j]==r['ys'][j]
    return dict(seen=n,correct=ok,unseen=sum(r['e'][0]>cut for r in rows),
                cross=sum(r['e'][4]>cut for r in rows),old=sum(v>cut for r in rows for v in r['e'][5:]))


def summarize(groups):
    out={}
    for k,rows in groups.items():
        def hits(m):
            return [sum(r[m][j]==r['ys'][j] for r in rows) for j in range(3)]
        lost=[sum(r['e'][j+1]<=.5 and r['delta'][j]==r['ys'][j] and r['actual'][j]!=r['ys'][j] for r in rows) for j in range(3)]
        diffs=[min(r['e'][1:4])-r['e'][0] for r in rows]
        out[k]=dict(actual=hits('actual'),delta=hits('delta'),native=hits('native'),
                    lost=lost,above=sum(v>0 for v in diffs),minimum=min(diffs),original=count(rows,.5))
    for limit in (0,6):
        # At fixed exposure caps both seen and correct counts are monotone in the threshold.
        # Evaluate the smallest feasible boundary of the complete set of partitions.
        def boundary(rows):
            unseen=sorted((r['e'][0] for r in rows),reverse=True)
            return max(unseen[limit],max(v for r in rows for v in r['e'][4:]))
        bounds={k:boundary(rows) for k,rows in groups.items()}
        for k,rows in groups.items():
            for name,cut in [('local',bounds[k]),('shared',max(bounds.values()))]:
                doc=count(rows,cut)
                assert doc['unseen']<=limit and doc['cross']==doc['old']==0
                out[k][name+str(limit)]=dict(cut=cut,**doc)
    return out


def serialize(obj):
    return (json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode()


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    groups=extract();report=summarize(groups);stop()
    if len(sys.argv)==1:
        assert read(HERE/'results/report.json')==report
        assert read(HERE/'results/cases.json.gz')==json.loads(serialize(groups))
    else:
        d=Path(sys.argv[1]);d.mkdir()
        (d/'report.json').write_bytes((json.dumps(report,indent=2,sort_keys=True)+'\n').encode())
        (d/'cases.json.gz').write_bytes(gzip.compress(serialize(groups),mtime=0))
    print('Verified',len(report),'groups')
