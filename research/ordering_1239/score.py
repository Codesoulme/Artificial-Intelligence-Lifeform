"""Reconstruct old decisions. Group and truth enter only for retrospective comparisons."""
import gzip, hashlib, json, sys, time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'carry_1238/results'
ARMS = ('base', 'metric', 'tail', 'tailMetric')


def read(p):
    raw = p.read_bytes()
    return json.loads(gzip.decompress(raw) if p.suffix == '.gz' else raw)


def digest(p):
    raw = p.read_bytes()
    return hashlib.sha256(raw if p.suffix == '.gz' else raw.replace(b'\r\n', b'\n')).hexdigest()


def replay():
    assert digest(SRC/'score.json') == read(SRC/'records.json')['score.json']
    data = read(SRC/'score.json')['seeds']
    output = {k: {} for k in ARMS}
    for seed, block in data.items():
        for r in block['rows']:
            for j, cue in enumerate((34, 35)):
                name = f"{seed}-{r['first']}-{r['number']:02}-{r['mode']}-{cue}"
                for k in ARMS:
                    a = r['arms'][k]['targets'][j]
                    assert 0 <= a['gap'] <= 1
                    assert a['answer'] == (a['raw'] if a['gap'] >= .125 else None)
                    assert name not in output[k]
                    output[k][name] = dict(gap=a['gap'], raw=a['raw'], answer=a['answer'],
                                           truth=r['truth'][j], labels=r['labels'], state=r['state'])
    return output


def groups(name):
    seed, first, n, mode, cue = name.split('-')
    pos = 'early' if cue == first else 'late'
    return ['all', seed, cue, pos, f'{seed}-{cue}-{pos}']


def summarize(u, d, tr):
    neg = max(d, key=lambda i: (tr[i]['gap'], i))
    pos = min(u, key=lambda i: (tr[i]['gap'], i))
    loss = ties = 0
    for i in u:
        for j in d:
            loss += tr[i]['gap'] < tr[j]['gap']
            ties += tr[i]['gap'] == tr[j]['gap']
    n = len(u)*len(d)
    return dict(u=len(u), d=len(d), lower=loss, ties=ties, auc=1-(loss+.5*ties)/n,
                minU=pos, maxD=neg, held=sum(tr[i]['answer'] is None for i in u))


def analyze(tr):
    assert len(tr) == 576
    u, d, pools = (defaultdict(list) for _ in range(3))
    for name, a in tr.items():
        seed, first, n, mode, cue = name.split('-')
        j = int(cue)-34
        y = a['labels'][3*j:3*j+3]
        if mode[j] == 'D':
            assert y[2] == y[0] != y[1] and a['truth'] is a['answer'] is None
            pools[f'{seed}-{first}-{mode}'].append(a['gap'])
            for g in groups(name): d[g].append(name)
        else:
            assert sorted(y+[a['truth']]) == list(range(4)) and a['raw'] == a['truth']
            for g in groups(name): u[g].append(name)
            u['UU' if mode == 'UU' else 'mixed'].append(name)
    assert len(pools) == 8 and all(len(a) == 24 for a in pools.values())
    cells = {g: summarize(v, d[g] if g in d else d['all'], tr) for g,v in u.items()}
    pairs, held, joint = {}, {}, defaultdict(dict)
    for name in u['all']:
        seed, first, n, mode, cue = name.split('-')
        a = tr[name]; x = a['gap']
        if mode == 'UU':
            other = name.replace('UU', 'DU' if cue == '34' else 'UD')
            b = tr[other]
            assert [i for i in range(6) if a['labels'][i] != b['labels'][i]] == [2 if cue == '34' else 5]
            pairs[name] = dict(other=other, difference=x-b['gap'])
        if a['answer'] is None:
            local = cells[groups(name)[-1]]['maxD']; overall = cells['all']['maxD']
            reason = 'within' if x <= tr[local]['gap'] else 'cross' if x <= tr[overall]['gap'] else 'clear'
            held[name] = dict(reason=reason, local=local, overall=overall)
        # Two D scores at least as high as this U prohibit accepting it under the cap.
        feasible = all(sum(z >= x for z in pool) < 2 for pool in pools.values())
        bucket = joint[f'{seed}-{first}-{mode}']
        bucket[n] = bucket.get(n, True) and feasible
    assert len(pairs) == 192 and len(joint) == 12 and all(len(x) == 24 for x in joint.values())
    return dict(cells=cells, held=held, paired=pairs, upper={g:sum(v.values()) for g,v in joint.items()})


def score(traces):
    return {k:analyze(traces[k]) for k in ARMS}


if __name__ == '__main__':
    start = time.perf_counter_ns()
    traces = replay(); doc = score(traces)
    timing = dict(ns=time.perf_counter_ns()-start, count=2304)
    if len(sys.argv) == 1:
        dst = HERE/'results'
        assert read(dst/'decisions.json.gz') == traces and read(dst/'score.json') == doc
        assert all(digest(dst/f) == v for f,v in read(dst/'records.json').items())
    else:
        dst = Path(sys.argv[1]); dst.mkdir(exist_ok=True)
        for key, obj in [('score.json',doc), ('decisions.json.gz',traces), ('timing.json',timing)]:
            raw = (json.dumps(obj, sort_keys=True, indent=2)+'\n').encode()
            with (dst/key).open('xb') as f:
                f.write(gzip.compress(raw,mtime=0) if key.endswith('.gz') else raw)
    print('Checked 2304 decisions and 768 paired changes')
