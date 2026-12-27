"""Rebuild matched contrasts independently from archived T1234 target pairs."""
import gzip,json,sys,math
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent


def audit(dest):
    raw=json.loads((HERE.parent/'mixed_1234/results/score.json').read_bytes())['seeds']
    scored=json.loads((dest/'score.json').read_bytes())
    tests=json.loads(gzip.decompress((dest/'decisions.json.gz').read_bytes()))['rows']
    counts=defaultdict(Counter);visited=set()
    lookup={(s,v['first'],v['mode'],v['number']):v for s,d in raw.items() for v in d['rows']}
    assert len(lookup)==288 and len(tests)==672
    for r in tests:
        if (HERE/'STOP').exists():raise SystemExit('STOP')
        s=r['seed'];n=r['number'];j=r['side'];a,m=r['left'];b,p=r['right']
        x=lookup[s,a,m,n];y=lookup[s,b,p,n];assert r['states']==[x['state'],y['state']]
        u=x['targets'][j];v=y['targets'][j]
        assert (s,n,j,a,m,b,p) not in visited;visited.add((s,n,j,a,m,b,p))
        if a==b:
            changed,=[k for k in range(6) if x['labels'][k]!=y['labels'][k]]
            assert m=='UU' and changed%3==2 and p[changed//3]=='D'
            kind='self' if changed//3==j else 'other'
            group='after' if a-34==j else 'before'
        else:
            assert a==34+j and x['labels']==y['labels'] and m==p
            kind='order'+m[j];group='repeat' if m[j]=='D' else ('both' if m=='UU' else 'mixed')
        assert kind==r['kind'] and group==r['group']
        for k,z in [('x',u),('y',v)]:
            assert r[k]==dict(raw=z['raw'],issued=z['answer'] is not None,gap=z['gap'])
        l=u['answer'] is not None;q=v['answer'] is not None;diff=abs(v['gap']-u['gap'])
        for seed in (s,'all'):
            for g in (group,'all'):
                c=counts['-'.join([kind,seed,g])];c['n']+=1;c['mean']+=diff;c['maximum']=max(c['maximum'],diff)
                c['raw']+=u['raw']!=v['raw'];c['left']+=l;c['right']+=q;c['flip']+=l!=q
                c['rise']+=q>l;c['drop']+=q<l
    assert len(counts)==33 and counts.keys()==scored['cells'].keys()
    for name,c in counts.items():
        c['mean']/=c['n'];assert dict(c)==scored['cells'][name]
    for k,verdict in scored['checks'].items():
        a=counts[k+'-all-all']
        assert verdict==(a['flip']/a['n']>=.05 and min(counts[k+'-'+s+'-all']['flip'] for s in raw)>0)
    print('Verified 672 unique pairs in 33 overlapping cells')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
