"""Check repair against averaged, last, pooled and shifted readouts."""
import gzip
import json
import sys
from pathlib import Path

SEEDS = (1173203, 1174217, 1175231, 1176245)
ARMS = tuple(a+'_'+b for a in ('stable','swap','alias') for b in ('clean','block'))
METHODS = ('old','last','avg','windows','pooled','shifted')


def summarize(src):
    worlds = {}
    for seed in SEEDS:
        doc = json.loads(gzip.decompress((src/f'{seed}.json.gz').read_bytes()))
        assert doc['seed'] == seed
        worlds[str(seed)] = {k:{s:v['scores'] for s,v in a.items()} for k,a in doc['results'].items()}
    summary = {}
    for stream in ('retry','random'):
        totals, checks = {}, {}
        for key in ARMS:
            group = [w[key][stream] for w in worlds.values()]
            for g in group:
                assert set(g) == set(METHODS)
                for name, row in g.items():
                    assert row['pairs'] == row['focus'] + row['rest'] == g['old']['pairs'] + row['gain'] - row['loss']
                    if 'fixed' in row:
                        assert row['pairs'] == g['avg']['pairs'] + row['vs_gain'] - row['vs_loss']
                        assert row['fixed'] + row['other'] + row['missed'] == g['avg']['bad']
                        assert row['agreed'] <= row['fixed']
            t = {m:{k:sum(g[m][k] for g in group) for k in group[0][m] if k!='digest'} for m in METHODS}
            totals[key] = t
            checks[key+'_each'] = all(g['windows']['pairs']>=g['avg']['pairs'] for g in group)
            if not key.startswith('stable'):
                for k in ('focus','rest'):
                    checks[key+'_'+k] = t['windows'][k] >= t['avg'][k]
                if key.endswith('clean'):
                    checks[key+'_last'] = t['windows']['focus'] >= t['last']['focus']
        count = {m:{k:sum(t[m][k] for t in totals.values()) for k in totals[ARMS[0]][m]} for m in METHODS}
        checks['total'] = count['windows']['pairs'] > max(count[m]['pairs'] for m in ('avg','shifted'))
        checks['retention'] = count['windows']['loss'] <= count['avg']['loss']
        checks['damage'] = count['windows']['damaged'] <= count['pooled']['damaged']
        summary[stream] = dict(totals=totals, counts=count, checks=checks, keep=all(checks.values()))
    return dict(summary=summary, worlds=worlds)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(summarize(Path(sys.argv[1])), sort_keys=True, indent=2))
