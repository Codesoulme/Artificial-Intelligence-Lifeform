"""Summarize prespecified checks by world and feedback source."""
from pathlib import Path
import json
import gzip
import sys

SEEDS = (1062119,1063133,1064147,1065161)
BASE = ('last','last_one','soft','shifted')
VOTE = ('matched','retry','random')


def summarize(src):
    worlds = {}
    for seed in SEEDS:
        doc = json.loads(gzip.decompress((src/f'{seed}.json.gz').read_bytes()))
        assert doc['seed']==seed and doc['peak_error']<1.e-9
        assert len(doc['results'])==6
        snap = doc['record']['states'][0]
        assert snap[:2]==snap[2:4]==snap[4:]
        for name in ('picks','feedback'):
            assert all(v[:2]==v[2:4]==v[4:] for v in doc['record'][name][:192])
        worlds[str(seed)] = {k:v['scores'] for k,v in doc['results'].items()}
    totals = {}
    for k in worlds[str(SEEDS[0])]:
        rows = [w[k] for w in worlds.values()]
        for r in rows:
            for m in BASE+VOTE:
                v = r[m]
                assert v['pairs']==v['focus']+v['rest']==r['last']['pairs']+v['gain']-v['loss']
                assert 0<=v['focus']<=768 and 0<=v['rest']<=2304
            if k.endswith('clean'):
                assert r['matched']==r['retry']
        totals[k] = {m:{f:sum(r[m][f] for r in rows) for f in rows[0][m] if f!='digest'} for m in BASE+VOTE}
    overall = {m:sum(t[m]['pairs'] for t in totals.values()) for m in BASE+VOTE}
    checks = {}
    for m in VOTE:
        c = {}
        for k,t in totals.items():
            c[k+'_each'] = all(w[k][m]['pairs']>=w[k]['last']['pairs'] for w in worlds.values())
            if not k.startswith('stable'):
                for f in ('focus','rest'):
                    c[k+'_'+f] = t[m][f]>=t['last'][f]
        c['total'] = overall[m]>max(overall[b] for b in BASE)
        checks[m] = dict(criteria=c,keep=all(c.values()))
    return dict(worlds=worlds,totals=totals,overall=overall,checks=checks)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(summarize(Path(sys.argv[1])),sort_keys=True,indent=2))
