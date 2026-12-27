"""Blind localization from changes of normalized readback scores."""
from pathlib import Path
from collections import defaultdict
import gzip, hashlib, json, sys, time

HERE = Path(__file__).resolve().parent
METHODS = ('mean','layer2','layer4','reverse','rise','absolute','disabled')
SRC = HERE.parent/'amend_1242/results'


def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def digest(p):
    raw = p.read_bytes()
    return hashlib.sha256(raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')).hexdigest()


def unique(x):
    return x.index(max(x)) if x.count(max(x))==1 else None


def blind(before,after):
    out = {}
    for k in METHODS:
        def get(z):
            if k=='layer2':return z[0]
            if k=='layer4':return z[1]
            return [(a+b)/2 for a,b in zip(*z,strict=True)]
        d = []
        for p,q in zip(before,after,strict=True):
            old,new = get(p),get(q if k!='disabled' else p)
            d.append([b if k=='absolute' else a-b if k=='reverse' else b-a for a,b in zip(old,new,strict=True)])
        mag = [max(v) if k=='rise' else sum(x*x for x in v) for v in d]
        out[k] = dict(index=unique(mag) if k!='absolute' else None,
                      predicted=[unique(v) for v in d],strength=mag)
    return out


def replay():
    out = {}; records=read(SRC/'records.json')
    for fname,sig in records.items():
        if not fname[0].isdigit():continue
        assert digest(SRC/fname)==sig
        doc=read(SRC/fname)
        for n,r in enumerate(doc['rows']):
            p,q=[r[t]['score'][2:8] for t in ('before','after')]
            tests=blind(p,q); rev=blind(p[::-1],q[::-1])
            for k,a in tests.items():
                idx=a['index']; assert rev[k]['index']==(None if idx is None else 5-idx)
                assert rev[k]['predicted']==a['predicted'][::-1] and rev[k]['strength']==a['strength'][::-1]
            pos=r['steps'][-1]['item']; new=r['steps'][-1]['receipt']
            old,=[s['receipt'] for s in r['steps'][:-1] if s['item']==pos]
            assert old!=new and tests['absolute']['predicted'][pos] in (old,new)
            key=f"{doc['seed']}-{doc['first']}-{n:02}"
            out[key]=dict(pos=pos,new=new,old=old,tests=tests)
    assert len(out)==96
    return out


def score(rows):
    groups=defaultdict(list)
    for key,r in rows.items():
        state='stale' if r['tests']['absolute']['predicted'][r['pos']]==r['old'] else 'changed'
        for g in ('all',key.rsplit('-',1)[0],state):groups[g].append(r)
    cells={}; checks={}
    for g,items in groups.items():
        cells[g]={}
        for k in METHODS:
            z=defaultdict(int); z['n']=len(items); z['worst']=None
            for r in items:
                i=r['pos'];v=r['tests'][k]; mag=v['strength']; pred=v['predicted']
                other=[x for j,x in enumerate(mag) if j!=i]; gap=mag[i]-max(other)
                z['worst']=min(gap,z['worst']) if z['worst'] is not None else gap
                z['located']+=v['index']==i; z['new']+=pred[i]==r['new']
                z['joint']+=v['index']==i and pred[i]==r['new']
                z['reported']+=v['index'] is not None or any(x is not None for x in pred)
                z['wins']+=sum(mag[i]>x for x in other); z['ties']+=sum(mag[i]==x for x in other)
                z['echo']+=sum(x==r['new'] for j,x in enumerate(pred) if j!=i)
            cells[g][k]=dict(z)
    checks['disabled']=cells['all']['disabled']['reported']==0
    checks['known']=cells['stale']['mean']['new']>=64 and all(a['mean']['new']>=22 for g,a in cells.items() if '-' in g)
    checks['joint']=all(a['mean']['joint']>=22 for g,a in cells.items() if '-' in g)
    return dict(cells=cells,checks=checks,passed=all(checks.values()))


if __name__ == '__main__':
    start = time.perf_counter_ns(); rows = replay(); doc = score(rows)
    timing = dict(count=len(rows),ns=time.perf_counter_ns()-start)
    if len(sys.argv)==1:
        dst = HERE/'results'
        assert read(dst/'score.json') == doc and read(dst/'decisions.json.gz') == rows
        assert all(digest(dst/k)==v for k,v in read(dst/'records.json').items())
    else:
        dst = Path(sys.argv[1]); dst.mkdir(exist_ok=True)
        for k,v in [('score.json',doc),('decisions.json.gz',rows),('timing.json',timing)]:
            raw = (json.dumps(v,sort_keys=True,indent=2)+'\n').encode()
            with (dst/k).open('xb') as f:
                f.write(gzip.compress(raw,mtime=0) if k.endswith('.gz') else raw)
    print('Replayed',len(rows),'queries. All conditions passed:',doc['passed'])
