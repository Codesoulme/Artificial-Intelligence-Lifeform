"""Offline veto diagnosis on two previously measured streams."""
from pathlib import Path
from collections import defaultdict
import gzip, hashlib, json, sys, time

HERE = Path(__file__).resolve().parent
METHODS = ('whiten','coverage','direct','delta','shift','swap','table')


def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def digest(p):
    raw = p.read_bytes()
    return hashlib.sha256(raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')).hexdigest()


def gate(target, probes):
    raw = target['energy'].index(min(target['energy']))
    ready = target['scope'] and not target['active'] and all(p['active'] for p in probes)
    decoded = {}
    for method in ('whiten','direct','delta'):
        decoded[method] = [p[method].index(max(p[method])) if p['active'] else None for p in probes]
    decoded['shift'] = [(x+1)%4 if x is not None else None for x in decoded['whiten']]
    distinct = {k:len(set(y))==3 for k,y in decoded.items()}
    answers = {k:raw if ready and v else None for k,v in distinct.items()}
    answers['coverage'] = raw if ready else None
    return dict(raw=raw, decoded=decoded, answers=answers, unique=distinct['whiten'], ready=ready)


def extract(r):
    final = r['steps'][-1]; features = []
    for q in range(8):
        scope = sum(final['fraction'][q])>.25
        active = scope and sum(final['coverage'][q])>1.98
        x = dict(energy=final['value'][q],scope=scope,active=active)
        for k in ('whiten','direct'):
            x[k] = [(a+b)/2 for a,b in zip(*r['scores32'][k][q],strict=True)]
        x['delta'] = [a-b for a,b in zip(final['after'][q],final['before'][q],strict=True)]
        features.append(x)
    return features


def replay():
    rows = {}
    for folder in ('residual_1232','mixed_1234'):
        src = HERE.parent/folder/'results'
        for key, sig in sorted(read(src/'records.json').items()):
            if not key.endswith('/trace.json.gz') or '-p0/' in key: continue
            assert digest(src/key)==sig
            data = read(src/key); queries = list(map(tuple,data['tests'][:8]))
            for b in data['batches']:
                for n,r in enumerate(b['rows'],data['part']):
                    features = extract(r)
                    sides = [[i for i,x in enumerate(queries) if x!=q and x[2]==q[2]] for q in queries[:2]]
                    results = [gate(features[j],[features[i] for i in idx]) for j,idx in enumerate(sides)]
                    # Only the table baseline and evaluator see observed receipts.
                    known = {s['item']+2:s['receipt'] for s in r['steps']}
                    for j,a in enumerate(results):
                        a['answers']['swap'] = a['raw'] if a['ready'] and results[1-j]['unique'] else None
                        labels = [known.get(i) for i in sides[j]]
                        condition = 'repeat' if None in labels else 'conflict' if len(set(labels))<3 else 'complete'
                        a['answers']['table'] = (set(range(4))-set(labels)).pop() if condition=='complete' else None
                        a.update(labels=labels, condition=condition, state=r['steps'][-1]['updated'])
                        name = f"{folder[-4:]}-{data['seed']}-{data['cue']}-{b['mode']}-{n:02}-{34+j}"
                        assert name not in rows; rows[name]=a
    return rows


def score(rows):
    cells = defaultdict(dict)
    for name,r in rows.items():
        f,seed,cue,mode,_,_ = name.split('-')
        for g in ['all',f,f+'-'+seed+'-'+cue]+(['cross'] if mode in ('UD','DU') else []):
            for k,y in r['answers'].items():
                z = cells[g].setdefault(k,dict(complete=0,right=0,held=0,conflict=0,leak=0,
                    repeat=0,early=0,handled=0,read=0,wrongRead=0))
                z[r['condition']] += 1
                if r['condition']=='complete':
                    z['held'] += y is None
                    z['right'] += y==r['answers']['table']
                elif r['condition']=='conflict': z['leak'] += y is not None
                else: z['early'] += y is not None
                z['handled'] += y==r['answers']['table']
                if k in r['decoded']:
                    for a,b in zip(r['labels'],r['decoded'][k],strict=True):
                        if a is None:continue
                        z['read'] += 1; z['wrongRead'] += a!=b
    checks = {g:(v['whiten']['handled']==v['table']['handled'] and not v['whiten']['wrongRead'])
              for g,v in cells.items()}
    cross = cells['cross']
    checks['paired'] = (cross['whiten']['handled']-cross['swap']['handled'])*4>=3*cross['table']['handled']
    return dict(cells=dict(cells),checks=checks,passed=all(checks.values()))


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
