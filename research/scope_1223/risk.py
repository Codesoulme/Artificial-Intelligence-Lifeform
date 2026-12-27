"""Enumerate possible unseen answers on each held negative. No model queries or fitting."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent/'results'


def risk(score):
    groups={}
    for seed,g in score['groups'].items():
        for arm,blocks in g['runs'].items():
            for cue,v in blocks.items():
                rows=[]
                for case in v['cases']:
                    if case['kind']!='held':continue
                    n=case['no'];y=case['receipt'];ban=n['mask']
                    row=dict(query=case['query'],source=n['source'],receipt=y,mask=ban)
                    for name,possible in [('unique',[j for j in range(4) if j!=y]),('same',[y]),('uniform',list(range(4)))]:
                        d=dict(worlds=len(possible),falseExclusion=int(ban in possible))
                        for method in ('scoped','forced','anyTask','shifted','native'):
                            d[method]=int(n[method] in possible)
                        row[name]=d
                    rows.append(row)
                assert len(rows)==48
                totals={k:{m:sum(r[k][m] for r in rows) for m in rows[0][k]} for k in ('unique','same','uniform')}
                assert totals['same']['falseExclusion']==v['diagnostic']['excluded']
                assert totals['uniform']['falseExclusion']==v['diagnostic']['excludedAny']
                assert totals['same']['falseExclusion']+totals['unique']['falseExclusion']==totals['uniform']['falseExclusion']
                assert totals['uniform']['scoped']==totals['uniform']['forced']==48
                groups[f'{seed}-{arm}-{cue}']=dict(rows=rows,totals=totals)
    return groups


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    tested=risk(json.loads((ROOT/'score.json').read_bytes()))
    assert tested==json.loads((ROOT/'risk.json').read_bytes())
    for k,v in tested.items():print(k,v['totals'])
