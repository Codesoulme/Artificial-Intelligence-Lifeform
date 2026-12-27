"""Evaluate all four interventions with the frozen T1245 readout."""
from pathlib import Path
from collections import defaultdict
import gzip, hashlib, json, sys, time

HERE = Path(__file__).resolve().parent
def pick(x):return x.index(max(x))


def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def digest(p):
    raw = p.read_bytes()
    return hashlib.sha256(raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')).hexdigest()


def decode(s):
    personal = [sum(v)>1.98 and on>.5 for v,on in zip(s['coverage'],s['scope'],strict=True)]
    choices = []
    for i,active in enumerate(personal):
        u,v = s['score'][i]
        choices.append(pick([x+y for x,y in zip(u,v)]) if active else pick(s['rank'][i]))
    targets = []
    for j in (0,1):
        idx = range(2+3*j,5+3*j)
        ready = s['scope'][j]>.5 and not personal[j] and all(personal[i] for i in idx)
        distinct = len({choices[i] for i in idx})==3
        targets.append(dict(raw=choices[j],covered=ready,distinct=distinct,
                            answer=choices[j] if ready and distinct else None))
    return dict(state=s['state'], targets=targets, active=personal, protected=choices[2:])




ARMS=('original','clear','project','both')


def measure(r,slot,y):
    out=decode(r); a,b=r['score'][slot+2]
    avg=[(x+z)/2 for x,z in zip(a,b)]
    out.update(layers=[pick(a),pick(b)],margin=avg[y]-max(v for j,v in enumerate(avg) if j!=y))
    return out


def replay(features=HERE/'results'):
    rows={}
    for seed in (282000,283000):
        for first in (34,35):
            key=f'{seed}-c{first}.json.gz'; cases=read(features/key)
            for name,folder in [('A','amend_1242'),('B','novel_1245')]:
                src=HERE.parent/folder/'results'
                assert digest(src/key)==read(src/'records.json')[key]
                ref=read(src/key)
                for n,(row,r) in enumerate(zip(cases[name],ref['rows'],strict=True)):
                    steps=r['steps'][:6];slot=steps[-1]['item']
                    data=row['arms'];assert set(data)==set(ARMS)
                    assert data['original']['read']==r['before']
                    y={s['item']:s['receipt'] for s in steps}; labels=[y[i] for i in range(6)]
                    pair=[labels[:3],labels[3:]]; conflict,=[i for i,v in enumerate(pair) if len(set(v))==2]
                    assert len(set(pair[1-conflict]))==3
                    arms={k:measure(data[k]['read'],slot,y[slot]) for k in ARMS}
                    rows[f'{name}-{seed}-{first}-{n:02}']=dict(labels=labels,slot=slot,conflict=conflict,
                        expected=6-sum(pair[1-conflict]),arms=arms)
    assert len(rows)==192
    return rows


def score(rows):
    cells=defaultdict(lambda:defaultdict(lambda:defaultdict(int)))
    for key,r in rows.items():
        d=r['conflict']; k=r['slot']; y=r['labels']; orig=r['arms']['original']
        for tag,v in r['arms'].items():
            a=v['protected']; u=v['targets'][1-d]; base=orig['protected']
            for g in ['all',key[0],key[:-3],('lastConflict' if k//3==d else 'lastClear')]:
                z=cells[g][tag];z['n']+=1
                z['last']+=a[k]!=y[k];z['previous']+=sum(a[i]!=y[i] for i in range(6) if i!=k)
                z['recovered']+=sum(a[i]==y[i]!=base[i] for i in range(6))
                z['lost']+=sum(a[i]!=y[i]==base[i] for i in range(6))
                z['layer2']+=v['layers'][0]!=y[k];z['layer4']+=v['layers'][1]!=y[k]
                z['warn']+=v['layers'][0]!=v['layers'][1]
                z['better']+=v['margin']>orig['margin'];z['worse']+=v['margin']<orig['margin']
                z['raw']+=u['raw']==r['expected'];z['right']+=u['answer']==r['expected']
                z['leak']+=v['targets'][d]['answer'] is not None
                z['old']+=sum(x!=i%4 for i,x in enumerate(a[6:]))
                z['route']+=sum(on!=(2<=i<8) for i,on in enumerate(v['active']))
    checks={}
    for tag,z in cells['all'].items():
        checks[tag]=dict(recall=z['last']==z['previous']==0,disagreement=z['warn']<5,
                         protected=z['right']==192 and z['leak']==z['old']==z['route']==0)
    return dict(cells={g:{k:dict(z) for k,z in a.items()} for g,a in cells.items()},
                checks=checks,passed=all(checks['clear'].values()))


if __name__ == '__main__':
    start = time.perf_counter_ns(); rows = replay(Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results'); doc = score(rows)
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
    print('Replayed',len(rows),'episodes. Primary intervention passed:',doc['passed'])
