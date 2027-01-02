"""Score the mean endpoint independently for the two predeclared cohorts."""
import gzip
import json
from pathlib import Path
import sys

DEV = (1173203,1174217,1175231,1176245)
HIST = (1062119,1063133,1064147,1065161)
ARMS = tuple(a+'_'+b for a in ('stable','swap','alias') for b in ('clean','block'))
POLICIES = ('first','entropy','diverge')
METHODS = ('old',)+tuple(p+'_'+m for p in POLICIES for m in ('last','avg'))


def read(src,phase,seed):
    obj = json.loads(gzip.decompress((src/f'{phase}-{seed}.json.gz').read_bytes()))
    assert obj['seed']==seed and set(obj['results'])==set(ARMS)
    return obj['results']


def add(rows,methods):
    return {m:{k:sum(row[m][k] for row in rows) for k in rows[0][m] if k!='digest'} for m in methods}


def cohort(src,seeds):
    worlds,trace = {},{}
    peak = 0.
    for seed in seeds:
        learned = read(src,'learned',seed)
        data = read(src,'graded',seed)
        trace[str(seed)] = {}
        for arm in ARMS:
            g,l = data[arm],learned[arm]
            assert set(l)==set(POLICIES) and set(g)==set(METHODS)
            for key,row in g.items():
                assert row['pairs']==row['focus']+row['rest']==g['old']['pairs']+row['gain']-row['loss']
                if key.endswith('_avg'):
                    assert row['pairs']==g['first_avg']['pairs']+row['vs_gain']-row['vs_loss']
            picks = {p:[k for a in l[p]['picks'] for k in a] for p in POLICIES}
            assert not any(picks['first']) and picks['entropy'][:16]==picks['diverge'][:16]
            stats = {}
            for m in POLICIES:
                peak = max(peak,l[m]['gap'])
                assert len(l[m]['picks'])==len(l[m]['feedback'])==96
                assert all(len(v)==16 for v in l[m]['picks']+l[m]['feedback'])
                assert all(0<=k<8 for k in picks[m])
                matches = {'same_'+p:sum(a==b for a,b in zip(picks[m],picks[p],strict=True)) for p in POLICIES}
                stats[m] = dict(**l[m]['stats'],**matches,n=len(picks[m]))
                assert stats[m]['selected']<=stats[m]['available']<=stats[m]['n']==1536
            trace[str(seed)][arm]=stats
        worlds[str(seed)]=data
    assert peak<1.e-9
    checks,totals,choices = {},{},{}
    for arm in ARMS:
        rows = [w[arm] for w in worlds.values()]
        t = totals[arm] = add(rows,METHODS)
        choices[arm] = add([w[arm] for w in trace.values()],POLICIES)
        checks[arm+'_each'] = all(r['diverge_avg']['pairs']>=r['first_avg']['pairs'] for r in rows)
        if not arm.startswith('stable'):
            for field in ('focus','rest'):
                checks[arm+'_'+field] = t['diverge_avg'][field]>=t['first_avg'][field]
    count = add(list(totals.values()),METHODS)
    selection = add(list(choices.values()),POLICIES)
    for p in ('first','entropy'):
        checks[p+'_total'] = count['diverge_avg']['pairs']>count[p+'_avg']['pairs']
        checks[p+'_retention'] = count['diverge_avg']['loss']<=count[p+'_avg']['loss']
    if seeds==HIST:
        checks['strict_history'] = count['diverge_avg']['loss']<count['first_avg']['loss']
    return dict(worlds=worlds,trace=trace,totals=totals,counts=count,choices=choices,selection=selection,
                checks=checks,keep=all(checks.values()),peak=peak)


def score(src):
    return dict(history=cohort(src,HIST),dev=cohort(src,DEV))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    print(json.dumps(score(Path(sys.argv[1])),sort_keys=True,indent=2))
