"""Recount the new and historical criteria separately."""
import gzip
import json
import sys
from pathlib import Path

SEEDS = (1173203, 1174217, 1175231, 1176245)
ARMS = tuple(a+'_'+b for a in ('stable','swap','alias') for b in ('clean','block'))
STREAMS = ('retry', 'random')
BASES = ('last', 'soft', 'last_one', 'avg')
ALL = (*BASES, 'freeze', 'trajectory')


def summarize(src):
    worlds = {}
    errors = []
    for seed in SEEDS:
        a, b = [json.loads(gzip.decompress((src / f'{prefix}{seed}.json.gz').read_bytes()))
                for prefix in ('', 'end-')]
        assert a['seed'] == b['seed'] == seed
        errors.append([a['peak_error'], *b['errors']])
        assert len(errors[-1]) == 3 and max(errors[-1]) < 1.e-9
        world = {}
        for key in ARMS:
            ref = a['results'][key]['scores']
            world[key] = {}
            for name in STREAMS:
                rows = b['results'][key][name]['scores']
                assert set(rows) == set(ALL) and rows['freeze'] == ref[name]
                for r in rows.values():
                    assert r['pairs'] == r['focus'] + r['rest'] == ref['last']['pairs'] + r['gain'] - r['loss']
                    assert 0 <= r['focus'] <= 768 and 0 <= r['rest'] <= 2304
                    assert 0 <= r['gain'] <= 3072 - ref['last']['pairs'] and 0 <= r['loss'] <= ref['last']['pairs']
                world[key][name] = rows
        worlds[str(seed)] = world
    summary = {}
    for name in STREAMS:
        totals = {}
        checks = {'freeze': {}, 'trajectory': {}}
        for key in ARMS:
            group = [w[key][name] for w in worlds.values()]
            t = {m: {k: sum(r[m][k] for r in group) for k in ('pairs','focus','rest','gain','loss','bad')} for m in ALL}
            totals[key] = t
            for m, c in checks.items():
                c[key+'_each'] = all(r[m]['pairs'] >= r['last']['pairs'] for r in group)
                if not key.startswith('stable'):
                    for k in ('focus', 'rest'):
                        c[key+'_'+k] = t[m][k] >= t['last'][k]
        counts = {m: {k: sum(t[m][k] for t in totals.values()) for k in ('pairs','gain','loss','bad')} for m in ALL}
        best = max(counts[m]['pairs'] for m in BASES)
        checks['freeze']['total'] = counts['freeze']['pairs'] > best
        checks['trajectory']['total'] = counts['trajectory']['pairs'] > max(best, counts['freeze']['pairs'])
        checks['trajectory']['retention'] = counts['trajectory']['loss'] <= counts['avg']['loss']
        summary[name] = dict(counts=counts, totals=totals, checks=checks,
                             keep={m: all(c.values()) for m, c in checks.items()})
    return dict(worlds=worlds, summary=summary, peak=list(map(max, zip(*errors))))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(summarize(Path(sys.argv[1])), sort_keys=True, indent=2))
