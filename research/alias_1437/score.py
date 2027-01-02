"""Aggregate the matched lamp changes."""
from pathlib import Path
import gzip
import json
import sys

SEEDS = (951701,952733,953765,954797)


def summarize(src):
    worlds = {}
    for seed in SEEDS:
        d = json.loads(gzip.decompress((src/f'{seed}.json.gz').read_bytes()))
        assert d['seed']==seed and d['peak_error']<1.e-9
        assert all(i!=j for i,j in zip(d['first'],d['second'],strict=True))
        for key in ('picks','feedback'):
            assert all(row[:2]==row[2:4]==row[4:] for row in d['record'][key][:192])
        worlds[str(seed)] = d['scores']
    totals,checks = {},{}
    for key in worlds[str(SEEDS[0])]:
        group = [w[key] for w in worlds.values()]
        for r in group:
            a,b = r['last'],r['last_one']
            assert b['pairs']==a['pairs']+b['gain']-b['loss']
            for row in (a,b):
                assert row['pairs']==row['focus']+row['rest']
                assert 0<=row['focus']<=768 and 0<=row['rest']<=2304
            if key.startswith('alias'):
                assert b['focus']<=576 and b['bad_lamps']>=16
        t = {m:{k:sum(r[m][k] for r in group) for k in group[0][m] if k!='digest'} for m in group[0]}
        totals[key] = t
        checks[key] = dict(each=all(r['last_one']['pairs']>=r['last']['pairs'] for r in group))
        if not key.startswith('stable'):
            checks[key].update({k:t['last_one'][k]>=t['last'][k] for k in ('focus','rest')})
    def keep(keys):
        return all(all(checks[k].values()) for k in keys) and any(
            totals[k]['last_one']['pairs']>totals[k]['last']['pairs'] for k in keys)
    return dict(worlds=worlds,totals=totals,checks=checks,keep=keep(list(totals)),
                bijective_only=keep([k for k in totals if not k.startswith('alias')]))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(summarize(Path(sys.argv[1])),sort_keys=True,indent=2))
