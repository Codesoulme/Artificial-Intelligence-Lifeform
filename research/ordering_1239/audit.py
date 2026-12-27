"""Independent rank audit from raw energy vectors and stored state fingerprints."""
import gzip, hashlib, json, sys
from collections import defaultdict
from bisect import bisect_left, bisect_right
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'carry_1238/results'


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes())


def audit(out):
    decisions = load(out/'decisions.json.gz'); report = load(out/'score.json')
    assert set(decisions) == set(report) == {'base','metric','tail','tailMetric'}
    manifest = load(ROOT/'records.json'); raw = defaultdict(dict)
    receipts = load(ROOT/'score.json')['seeds']
    for seed in ('282000','283000'):
        index = {(r['first'],r['mode'],r['number']):r for r in receipts[seed]['rows']}
        for cue in (34,35):
            for start in (0,8,16):
                key = f'{seed}-c{cue}-p{start+1}/trace.json.gz'
                assert hashlib.sha256((ROOT/key).read_bytes()).hexdigest() == manifest[key]
                for batch in load(ROOT/key)['batches']:
                    m = batch['mode']
                    for n,item in enumerate(batch['rows'], start):
                        r = index[cue,m,n]; labels = r['labels']
                        assert item['states'][-1] == r['state']
                        for arm, vals in item['values'].items():
                            for j,v in enumerate(vals[:2]):
                                name = f'{seed}-{cue}-{n:02}-{m}-{34+j}'
                                a = decisions[arm][name]; order = sorted(range(4),key=v.__getitem__)
                                delta = v[order[1]] - v[order[0]]; gap = delta/sum(v)
                                assert a['state'] == r['state'] and a['labels'] == labels
                                assert gap == a['gap'] and order[0] == a['raw']
                                assert a['answer'] == (order[0] if 8*delta >= sum(v) else None)
                                missing = set(range(4))-set(labels[j*3:j*3+3]); known = len(missing)==1
                                assert known == (m[j]=='U') and a['truth'] == (min(missing) if known else None)
                                assert (not known and 8*delta < sum(v)) or (known and order[0] in missing)
                                assert name not in raw[arm]
                                raw[arm][name] = (gap,known)
    assert set(raw) == set(report)
    for arm, rows in raw.items():
        assert len(rows) == len(decisions[arm]) == 576
        doc = report[arm]; by = defaultdict(list); pools = defaultdict(list); pairs = {}
        cells = {}; held = {}; ceiling = defaultdict(list)
        for name,(gap,known) in rows.items():
            seed, cue, n, m, q = name.split('-')
            pos = ['late','early'][int(q == cue)]
            cell = '-'.join((seed,q,pos)); cells[name] = cell
            for key in ['all',q,seed,pos,cell]: by[key].append(name)
            if not known:
                pools[seed,cue,m].append(gap)
                other = f'{seed}-{cue}-{n}-UU-{q}'
                left, right = [decisions[arm][p]['labels'] for p in (other,name)]
                exp = left.copy(); j = 0 if q=='34' else 3; exp[j+2] = left[j]
                assert exp == right
                pairs[other] = dict(other=name,difference=rows[other][0]-gap)
            for label in ['UU','mixed']:
                if not known or (m=='UU') == (label=='UU'): by[label].append(name)
        assert pairs == doc['paired'] and len(pairs)==192
        assert len(by)==17 and set(by) == set(doc['cells'])
        for g, names in by.items():
            u = sorted((rows[i][0],i) for i in names if rows[i][1])
            d = sorted((rows[i][0],i) for i in names if not rows[i][1]); v = [x for x,_ in d]
            if g.count('-')==2: assert (len(u),len(d))==(48,24)
            below = sum(bisect_left(v,x) for x,_ in u)
            le = sum(bisect_right(v,x) for x,_ in u); total = len(u)*len(d)
            entry = doc['cells'][g]
            assert abs(entry['auc']-(le+below)/(2*total)) < 1e-14
            assert entry == dict(auc=entry['auc'],u=len(u),d=len(d),lower=total-le,ties=le-below,
                                 held=sum(x < .125 for x,_ in u),minU=u[0][1],maxD=d[-1][1])
        # A group with more than one accepted D violates the cap. Check via order statistics.
        boundary = max(sorted(lst)[-2] for lst in pools.values())
        for name,(x,known) in rows.items():
            if not known: continue
            seed, cue, n, mode, q = name.split('-')
            if x < .125:
                global_d = doc['cells']['all']['maxD']; local = doc['cells'][cells[name]]['maxD']
                reason = 'clear' if x > rows[global_d][0] else 'cross' if x > rows[local][0] else 'within'
                held[name] = dict(reason=reason,local=local,overall=global_d)
            if mode == 'UU' and q == '35': continue
            if mode == 'UU': x = min(x,rows[name[:-2]+'35'][0])
            ceiling[f'{seed}-{cue}-{mode}'].append(x > boundary)
        assert held == doc['held'] and doc['upper'] == {k:sum(v) for k,v in ceiling.items()}
    print('Audited 12 raw traces, 68 rank summaries, all pairs, refusals and 48 bounds')


if __name__ == '__main__':
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'results')
