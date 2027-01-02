"""Aggregate the pre-specified comparisons without treating pairs as independent worlds."""
from pathlib import Path
import gzip
import json
import sys

SEEDS = (841603,842621,843639,844657)
CONDITIONS = ('clean','iid','block')
METHODS = ('stop','last','mean')


def summarize(root):
    worlds = {}
    for seed in SEEDS:
        d = json.loads(gzip.decompress((root/f'{seed}.json.gz').read_bytes()))
        assert seed==d['seed'] and d['peak_error']<1.e-9
        assert d['record']['states'][0][:3]==d['record']['states'][0][3:]
        for series in ('picks','feedback'):
            assert all(v[:3]==v[3:] for v in d['record'][series][:192])
        scores = d['scores']
        for c in CONDITIONS:
            stable,shift = scores['stable_'+c],scores['shift_'+c]
            assert stable['stop']['rest']==shift['stop']['rest']
            for arm in (stable,shift):
                for k in METHODS:
                    row = arm[k]
                    assert row['pairs']==row['focus']+row['rest']==arm['stop']['pairs']+row['gained']-row['lost']
                    assert 0<=row['focus']<=768 and 0<=row['rest']<=2304
                assert arm['oracle']==arm['last']['focus']+arm['mean']['rest']
        worlds[str(seed)] = scores
    totals = {}
    checks = {}
    for c in CONDITIONS:
        for regime in ('stable','shift'):
            key = regime+'_'+c
            rows = [w[key] for w in worlds.values()]
            total = {method:{m:sum(row[method][m] for row in rows)
                             for m in ('pairs','focus','rest','gained','lost','bad','full')}
                     for method in METHODS}
            total['oracle'] = sum(row['oracle'] for row in rows)
            totals[key] = total
            a,b,m = (total[k] for k in METHODS)
            if regime=='stable':
                checks[key+'_all'] = all(r['mean']['pairs']>=r['last']['pairs'] for r in rows)
                if c!='clean':
                    checks[key+'_gain'] = m['pairs']>max(a['pairs'],b['pairs'])
                    checks[key+'_retention'] = m['lost']<b['lost']
            else:
                for segment in ('focus','rest'):
                    checks[key+'_'+segment] = m[segment]>=b[segment]
    return dict(worlds=worlds,totals=totals,criteria=checks,keep=all(checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(summarize(Path(sys.argv[1])),sort_keys=True,indent=2))
