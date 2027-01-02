"""Score each historical cohort separately. Supports merged or split records."""
import gzip
import json
from pathlib import Path
import sys

DEV = (1173203,1174217,1175231,1176245)
HIST = (1062119,1063133,1064147,1065161)
ARMS = tuple(a+'_'+b for a in ('stable','swap','alias') for b in ('clean','block'))
METHODS = ('old','last','avg','windows','peers','rotated','sparse','dense')


def unpack(src,seed):
    name = f'{seed}.json.gz'
    if (src/name).is_file():
        world = json.loads(gzip.decompress((src/name).read_bytes()))
    else:
        world = dict(seed=seed,results={})
        for j in range(3):
            group = json.loads(gzip.decompress((src/f'group{j}-{name}').read_bytes()))
            assert group['seed']==seed and set(group['results'])==set(ARMS[j*2:j*2+2])
            world['results'].update(group['results'])
    assert world['seed']==seed and set(world['results'])==set(ARMS)
    return world


def totals(rows):
    return {m:{k:sum(g[m][k] for g in rows) for k in rows[0][m] if k!='digest'} for m in METHODS}


def cohort(src,seeds):
    worlds = {}
    ties = {s:[] for s in ('retry','random')}
    groups = {s:0 for s in ties}
    multiple = {s:0 for s in ties}
    for seed in seeds:
        world = unpack(src,seed)['results']
        worlds[str(seed)] = {k:{s:r['scores'] for s,r in v.items()} for k,v in world.items()}
        for key,arms in world.items():
            assert set(arms)==set(ties)
            for s,r in arms.items():
                for row in r['trials']:
                    groups[s]+=1
                    multiple[s]+=len(row['positions'])>1
                    if row['hits'].count(max(row['hits']))>1:
                        ties[s].append(dict(seed=seed,arm=key,**row))
    summary = {}
    for s in ties:
        table,checks = {},{}
        rows = []
        for key in ARMS:
            group = [world[key][s] for world in worlds.values()]
            for g in group:
                assert set(g)==set(METHODS)
                for m,r in g.items():
                    assert r['pairs']==r['focus']+r['rest']==g['old']['pairs']+r['gain']-r['loss']
                    if 'fixed' in r:
                        assert r['pairs']==g['avg']['pairs']+r['vs_gain']-r['vs_loss']
                    if m in ('sparse','dense'):
                        assert r['fixed']+r['removed_fixed']==g['peers']['fixed']
                        assert r['damaged']<=g['peers']['damaged']
            rows.extend(group)
            t = table[key] = totals(group)
            checks[key+'_each'] = all(g['sparse']['pairs']>=g['avg']['pairs'] for g in group)
            if not key.startswith('stable'):
                for k in ('focus','rest'):
                    checks[key+'_'+k] = t['sparse'][k]>=t['avg'][k]
                if key.endswith('clean'):
                    checks[key+'_last'] = t['sparse']['focus']>=t['last']['focus']
        count = totals(rows)
        z = count['sparse']
        checks['total'] = z['pairs']>max(count[m]['pairs'] for m in ('avg','windows','rotated'))
        checks['retention'] = z['loss']<=count['avg']['loss']
        checks['damage'] = z['damaged']<count['windows']['damaged']
        assert len(checks)==19
        checks['each_peers'] = all(g['sparse']['pairs']>=g['peers']['pairs'] for g in rows)
        checks['dense'] = z['pairs']>=count['dense']['pairs']
        checks['no_removed_fixes'] = z['removed_fixed']==0
        checks['no_damage'] = z['damaged']==0
        strict = z['pairs']>max(count[k]['pairs'] for k in ('dense','peers'))
        summary[s] = dict(counts=count,groups=groups[s],multiple=multiple[s],ties=ties[s],
                          totals=table,checks=checks,strict=strict)
    strict = any(v['strict'] for v in summary.values())
    return dict(worlds=worlds,summary=summary,strict=strict,
                keep=strict and all(all(v['checks'].values()) for v in summary.values()))


def score(src):
    return dict(dev=cohort(src,DEV),history=cohort(src,HIST))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(json.dumps(score(Path(sys.argv[1])),sort_keys=True,indent=2))
