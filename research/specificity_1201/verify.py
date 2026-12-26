"""Independent scalar audit of the T1201 decomposition. Standard library only."""
from pathlib import Path
from statistics import fmean
import argparse
import gzip
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'feedback_1200/results'
EPS = 1e-12
Y = range(4)
Q = range(16)


def near(a,b):
    assert abs(a-b) <= EPS, (a,b)


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())


def top(z):
    return max(Y,key=z.__getitem__)


def verify_case(cases, report, cue, previous):
    base=cases[0]['baseline']
    vectors=[[branch['scores'] for branch in case['branches']] for case in cases]
    assert len(vectors)==16 and all(len(v)==4 for v in vectors)
    assert all(case['baseline']==base for case in cases)
    axis=cue-34 if cue!=33 else 0
    def attrs(i):return divmod(i,4)
    def matches(i,j):return attrs(i)[axis]==attrs(j)[axis]
    metrics=[dict(same=0,new=0,repeat=0,damage=0) for _ in range(3)]
    total=local=0.
    for y in Y:
        for j in range(32):
            deltas=[[v[y][j][k]-base[j][k] for k in Y] for v in vectors]
            common=[fmean(col) for col in zip(*deltas)]
            for k in Y:near(common[k]-fmean(common),report['common'][y][j][k])
            for i in Q:
                z=vectors[i][y][j]
                # Subtract the full mean change. The class-independent offset cannot affect argmax.
                adj=[z[k]-common[k] for k in Y]
                res=[deltas[i][k]-common[k] for k in Y]
                total+=sum((v-fmean(deltas[i]))**2 for v in deltas[i])
                local+=sum((v-fmean(res))**2 for v in res)
                assert top(adj)==report['adjustedAnswers'][i][y][j]
                if j>=16:
                    for idx,s in enumerate((z,adj)):
                        metrics[idx]['damage']+=int(top(base[j])==j%4 and top(s)!=j%4)
                    continue
                field='same' if i==j else ('new' if matches(i,j) else 'repeat')
                metrics[0][field]+=int(top(z)==y)
                metrics[1][field]+=int(top(adj)==y)
                winners=[k for k in Y if max(res)-res[k]<=EPS]
                metrics[2][field]+=(y in winners)/len(winners)
    near(local/total,report['residualShare'])
    for m,field in zip(metrics,('raw','adjusted','residual')):
        for key in report[field]:
            near(report[field][key],m[key] if key!='selectivity' else m['new']/192-m['repeat']/768)
    assert previous['same']['correct']==metrics[0]['same'] and previous['stats']['damaged']==metrics[0]['damage']
    if cue!=33:
        assert previous['transfer']['correct']==metrics[0]['new'] and previous['otherRepeats']==metrics[0]['repeat']
    p=report['pairs'];all_gaps=[];wins=ties=0
    for y in Y:
        # Average every difference of two class differences across the nine
        # distinct off-target receipt and output-class pairs. Baseline cancels.
        table=[[fmean((v[y][j][y]-v[y][j][k])-(v[u][j][y]-v[u][j][k]) for k in Y if k!=y for u in Y if u!=y)
                for j in Q] for v in vectors]
        offsets=[fmean(a) for a in table]
        gaps=[]
        for j in Q:
            col=[table[i][j]-offsets[i] for i in Q]
            for i in Q:near(col[i]-fmean(col),report['matrix'][i][y][j])
            pairs=[col[a]-col[b] for a in Q if a!=j and matches(a,j)
                   for b in Q if b!=j and attrs(b)[1-axis]==attrs(j)[1-axis]]
            assert len(pairs)==9
            w=sum(d>EPS for d in pairs); t=sum(abs(d)<=EPS for d in pairs)
            assert w==p['perProbeWins'][y][j] and t==p['perProbeTies'][y][j]
            near(fmean(pairs),p['gaps'][y][j]);gaps.append(fmean(pairs))
            wins+=w;ties+=t
        near(fmean(gaps),p['byReceipt'][y]);all_gaps.extend(gaps)
    near(fmean(all_gaps),p['mean']);near((wins+ties/2)/576,p['rate'])
    assert (wins,ties,sum(g>EPS for g in all_gaps))==(p['wins'],p['ties'],p['positive'])


def audit(source, path):
    results=read(path); previous=read(source/'score.json'); hashes=read(source/'traces.json')
    assert len(results)==12 and set(results)==set(previous)
    for key,r in results.items():
        prefix,cue=key.rsplit('-',1)
        cases=[]
        for n in (0,8):
            name=f'{prefix}-96-{cue}-{n}/trace.json.gz'
            assert hashlib.sha256((source/name).read_bytes()).hexdigest()==hashes[name]
            cases.extend(read(source/name)['samples'])
        verify_case(cases,r,int(cue),previous[key])
        if 'multi' in key and cue!='33':
            p=r['pairs']; control=results[key.replace('multi','single')]['pairs']
            blind=results[prefix+'-33']['pairs']['mean']*(1 if cue=='34' else -1)
            checks=dict(strength=p['mean']>=1/10000,direction=p['positive']>=40,
                        receipts=sum(x>EPS for x in p['byReceipt'])>=3,vsHidden=p['mean']>blind,
                        ranking=(2*p['wins']+p['ties'])*5>=3456,
                        vsSingle=(2*(p['wins']-control['wins'])+p['ties']-control['ties'])*20>=1152)
            assert checks==r['checks'] and all(checks.values())==r['passed']
    print('Verified all 12 settings, 768 contrasts and 6912 pair comparisons.')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=SOURCE)
    cli.add_argument('--cases',type=Path,default=HERE/'results/cases.json.gz')
    a=cli.parse_args();audit(a.source,a.cases)
