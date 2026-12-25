"""Post-hoc measurement of states that cannot recover and a fixed-time reset control."""
import gzip
import json
from pathlib import Path
import sys
import run1177 as run


def main(dest):
    r = json.loads((dest/'report.json').read_bytes())
    fit = r['fit']
    assert fit['rule']==[0,0,0,0,0,2,3,3]
    totals = {}
    example = None
    with gzip.open(dest/'events.jsonl.gz','rt') as stream:
        for line in stream:
            s,d = json.loads(line)
            arm = s['arm']
            if arm not in ('stable','switch'):
                continue
            run.guard()
            original = d['learn'][0]
            before = original[5][3]
            zero = [i for i,v in enumerate(before) if v==0]
            g = s['structure'][10]
            same = [k for k,(i,j) in enumerate(run.PAIRS) if g[i]==g[j]]
            assert len(same)==3 and all(e[3][i]==0 for i in zero for e in original[6:])
            trapped = set(zero).intersection(same)
            for label in ('intact','reset'):
                mem = before if label=='intact' else [1]*15
                agg = totals.setdefault(arm+'/'+label,[0]*10)
                agg[0] += 1
                agg[1] += len(zero)
                agg[2] += len(trapped)
                decisions = []
                for t in range(6,12):
                    q = run.decide('learn',mem,fit,s['order'][t])
                    h = [s['reports'][4+t][j] for j in q]
                    subset = set(run.indices(q))
                    dup = bool(subset.intersection(same))
                    stuck = bool(subset.intersection(trapped))
                    accepted = int(sum(h)>=2)
                    err = accepted!=s['signs'][t]
                    mem = run.observe(mem,list(zip(q,h)),fit['rule'])
                    if label=='intact':
                        assert [q,h,accepted,mem]==original[t][:4]
                    agg[3] += dup
                    agg[4] += stuck
                    agg[5] += err
                    agg[6] += err and dup
                    agg[7] += err and stuck
                    agg[8] += q!=original[t][0]
                    agg[9] += accepted!=original[t][2]
                    decisions.append([q,h,accepted,err])
                if label=='intact':
                    baseline = decisions
                elif arm=='switch' and example is None:
                    for t,(a,b) in enumerate(zip(baseline,decisions),6):
                        if a[-1] and not b[-1] and set(run.indices(a[0])).intersection(trapped):
                            example = dict(seed=s['seed'],message=t,old=s['structure'][9],new=g,prior=before,
                                           actual=a,reset=b,truth=s['signs'][t])
                            break
    for arm in ('stable','switch'):
        a = totals[arm+'/intact']
        assert [a[5],a[3]]==r['totals'][arm+'/learn'][4:6]
    result = dict(totals=totals,example=example)
    run.save(dest/'diagnosis.json',result)
    print(result)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main(Path(sys.argv[1]))
