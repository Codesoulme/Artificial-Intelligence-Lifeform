"""Post-hoc audit of the tie. No alternative parameters or decisions."""
from pathlib import Path
import sys,json
from collections import defaultdict
HERE=Path(__file__).resolve().parent


def explain(score):
    result={}
    for seed,g in score['groups'].items():
        for c,d in g['runs']['cue'].items():
            byq=defaultdict(list);triggers=[];wins=[];losses=[]
            for a,b in zip(d['cases'],g['runs']['constant'][c]['cases'],strict=True):
                assert all(a[k]==b[k] for k in ('query','receipt','kind'))
                if a['kind']!='held':continue
                axes=('yes','no');q=tuple(a['query']);y=a['receipt']
                def used(r):return [int(sum(r[k]['energy'])>1) for k in axes]
                def wins_pair(r):return r['yes']['forced']==y!=r['no']['forced']
                same=all(a[k][m]==b[k][m] for k in axes for m in ('forced','selective'))
                triggers.append((used(a),used(b),same))
                if wins_pair(a) and not wins_pair(b):wins.append([*q,y])
                if not wins_pair(a) and wins_pair(b):losses.append([*q,y])
                byq[q].append(dict(y=y,correct=a['yes']['forced']==y,base=a['no']['frozen'],
                                   other=a['no']['forced'],used=used(a),passed=wins_pair(a)))
            assert len(byq)==12 and len(triggers)==48
            independent=0;hits=0;failures=[]
            for q,items in byq.items():
                assert sorted(r['y'] for r in items)==list(range(4))
                if all(r['used'][1]==0 and r['other']==r['base'] for r in items) and len({r['base'] for r in items})==1:
                    independent+=1
                    assert sum(r['passed'] for r in items)<=3
                hits+=sum(r['passed'] for r in items)
                failures.extend([*q,r['y']] for r in items if not r['passed'])
            result[f'{seed}-{c}']=dict(passCount=hits,ceilingIfOtherFixed=3*len(byq),
                independent=independent,failed=failures,added=wins,lost=losses,
                cueTrigger=[sum(r[0][j] for r in triggers) for j in (0,1)],
                fixedTrigger=[sum(r[1][j] for r in triggers) for j in (0,1)],
                identical=sum(r[2] for r in triggers))
    return result


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    root=HERE/'results'
    results=explain(json.loads((root/'score.json').read_bytes()))
    assert results==json.loads((root/'diagnosis.json').read_bytes())
    for k,v in results.items():print(k,v['independent'],v['passCount'],v['fixedTrigger'],v['identical'])
