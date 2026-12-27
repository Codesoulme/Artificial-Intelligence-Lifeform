"""Replay the original four-layer states. No parameter or threshold fitting."""
from pathlib import Path
from collections import defaultdict
import gzip, hashlib, json, sys, time

HERE = Path(__file__).resolve().parent
SRC = HERE.parent/'mixed_1234/results'
METHODS = ('scoped','coverage','promise','unbound','margin','lookup','symbolic')


def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix=='.gz' else raw)


def digest(p):
    raw = p.read_bytes()
    return hashlib.sha256(raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')).hexdigest()


def neural(q, notice, vectors):
    # Only public inputs and their projected features are visible to this function.
    scope, personal, e = vectors[q]
    full = all(v[1] for x,v in vectors.items() if x!=q)
    same = notice == (q[2],True)
    raw = min(range(4),key=e.__getitem__)
    lo, nxt = sorted(e)[:2]
    ready = scope and not personal and sum(e)>0
    tests = dict(scoped=same and full, coverage=full, promise=same,
                 unbound=full and notice[1], margin=8*(nxt-lo)>=sum(e))
    return {k:raw if ready and ok else None for k,ok in tests.items()}


def table(q, notice, history):
    known = {x:y for x,y in history.items() if x[2]==q[2]}
    used = set(known.values())
    valid = notice==(q[2],True) and len(known)==len(used)==3 and q not in known
    return dict(lookup=history.get(q),symbolic=(set(range(4))-used).pop() if valid else None)


def replay(features=HERE/'results'):
    result = {}; records = read(SRC/'records.json')
    for key, signature in sorted(records.items()):
        if not key.endswith('trace.json.gz') or '-p0/' in key: continue
        assert digest(SRC/key) == signature
        doc = read(SRC/key); questions = list(map(tuple,doc['tests'][:8]))
        assert list(map(list,questions[2:])) == doc['items'] and len(set(questions))==8
        more = read(features/f"{doc['seed']}-c{doc['cue']}.json.gz")
        for batch in doc['batches']:
            m = batch['mode']
            for n,r in enumerate(batch['rows'],doc['part']):
                history = {}
                for step,s in enumerate(r['steps'],1):
                    item = questions[2+s['item']]; assert item not in history
                    history[item] = s['receipt']
                    for j,q in enumerate(questions[:2]):
                        c = q[2]; seen = [y for x,y in history.items() if x[2]==c]
                        if m!='UU' and (m[j]!='D' or len(seen)!=3): continue
                        if step<6:
                            plus = more[f'{n:02}-{m}-{step}']; assert plus['state']==s['updated']
                            fractions = s['fraction']+plus['fraction']; cover = s['coverage']+plus['coverage']
                        else: fractions,cover = s['fraction'],s['coverage']
                        vectors = {}
                        for i,x in enumerate(questions):
                            if x[2]!=c: continue
                            scope = sum(fractions[i])>.25
                            active = scope and sum(cover[i])>1.98
                            if i<len(s['scope']): assert scope == bool(s['scope'][i]) and active == bool(sum(s['energy'][i]))
                            vectors[x] = (scope,active,s['value'][j] if x==q else None)
                        assert len(vectors)==4 and q not in history
                        notices = dict(valid=(c,True),missing=(None,False),other=(69-c,True),claim=(c,False))
                        if len(seen)==3: notices['lie'] = (c,True)
                        if m!='UU': notices = {'conflict':(c,True)}
                        for condition,notice in notices.items():
                            choices = neural(q,notice,vectors) | table(q,notice,history)
                            # Only the evaluator may use the world type, possible outcomes or step index.
                            possible = set(range(4)); group = condition
                            if condition=='valid':
                                possible -= set(seen)
                                group = 'unique' if len(possible)==1 else 'early'
                            if condition=='lie': possible = set(seen)
                            name = f"{doc['seed']}-{doc['cue']}-{n:02}-{m}-{step}-{c}-{group}"
                            assert name not in result
                            result[name] = dict(state=s['updated'], seen=seen, notice=list(notice),
                                                possible=sorted(possible),choices=choices)
    return result


def score(rows):
    cells = defaultdict(dict)
    for key,r in rows.items():
        seed,first,_,_,_,_,world = key.split('-')
        ys = r['possible']; choices = r['choices']
        for g in ('all',seed+'-'+first):
            for k,value in choices.items():
                z = cells[g].setdefault(world,{}).setdefault(k,dict(n=0,issued=0,worlds=0,
                    wrongWorlds=0,right=0,disagree=0))
                z['n'] += 1; z['worlds'] += len(ys)
                z['issued'] += value is not None
                z['wrongWorlds'] += sum(value!=y for y in ys) if value is not None else 0
                z['right'] += ys==[value]
                z['disagree'] += value!=choices['symbolic']
    checks = {}
    for g,worlds in cells.items():
        a = worlds['unique']['scoped']
        checks[g] = dict(unique=a['right']==a['n'],
            cautious=all(worlds[k]['scoped']['issued']==0 for k in ('early','missing','other','claim')),
            conflict=worlds['conflict']['scoped']['issued']==0)
    return dict(cells=dict(cells),checks=checks,passed=all(all(v.values()) for v in checks.values()))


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
    print('Replayed',len(rows),'queries. All conditions passed:',doc['passed'])
