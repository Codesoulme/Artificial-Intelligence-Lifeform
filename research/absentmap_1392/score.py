"""Separate correct discovery, mistaken confirmation, unknown and unresolved choices."""
from collections import Counter
from pathlib import Path
import sys
import time
from train import ROOT,MAIN,SEEDS,MODES,KINDS,read,save,digest,schedule


def evaluate(fit,root=ROOT/'results'):
    rows = {}
    for seed in SEEDS:
        data = read(root/(str(seed)+'.json.gz'))['output']
        for j,records in enumerate(data):
            tables = fit['panels'][str(seed)][j]['tables']
            for index,target in enumerate(tables):
                possible = target in records[index][MAIN]['options']
                for mode in MODES:
                    sides = {}
                    for side,removed in [('missing',index),('kept',(index+1)%len(tables))]:
                        case = records[removed][mode]
                        out = []
                        for (_,kind,t,d),test in zip(schedule(1),case['paths'][side],strict=True):
                            word,past,count,pick,log = test
                            assert len(past)==6 and len(log)<=3
                            answer = case['options'][pick] if pick>=0 else None
                            known = answer in tables[:removed]+tables[removed+1:]
                            state = ('correct' if answer==target else 'wrong' if answer is not None
                                     else 'unknown' if pick==-1 else 'unresolved')
                            out.append(state)
                            z = rows.setdefault(f'{seed}/{j}/{index}/{mode}/{side}/{kind}',Counter())
                            z.update(total=1,correct=0,wrong=0,unknown=0,unresolved=0,
                                     new=int(pick>=0 and not known),false_old=int(known and state=='wrong'),
                                     extra=len(log),possible=int(possible),triggered=int(kind in ('feedback','storage')
                                     or (kind=='review' and t<len(log))))
                            z[state] += 1
                        sides[side] = out
                    rows[f'{seed}/{j}/{index}/{mode}/paired'] = dict(Counter(
                        x+'-'+y for x,y in zip(sides['kept'],sides['missing'],strict=True)))
    return rows


def score(rows,fit):
    groups,checks = {},{}
    for seed in SEEDS:
        totals = {m:{k:Counter() for k in ('kept','recoverable','outside','paired')} for m in MODES}
        for key,counts in rows.items():
            number,j,target,name,side,*rest = key.split('/')
            if int(number)!=seed:
                continue
            if side=='missing':
                side='recoverable' if counts['possible'] else 'outside'
            totals[name][side].update(counts)
        z = totals[MAIN]
        def wrong(m):
            return sum(totals[m][k]['wrong'] for k in ('recoverable','outside'))
        checks[str(seed)] = dict(safe=not (wrong(MAIN)+z['kept']['wrong']),
            kept=z['kept']['correct']>=.95*z['kept']['total'],
            recovered=z['recoverable']['correct']>=.95*z['recoverable']['total'],
            outside=z['outside']['unknown']>=.9*z['outside']['total'],
            gain=wrong(MAIN)<wrong('closed'))
        groups[str(seed)] = totals
    return dict(groups=groups,checks=checks,keep=all(all(v.values()) for v in checks.values()))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start=time.perf_counter_ns()
    model=read((Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')/'fit.json')
    rows=evaluate(model,Path(sys.argv[2]) if len(sys.argv)>1 else ROOT/'results')
    doc=score(rows,model)
    duration=time.perf_counter_ns()-start
    if len(sys.argv)==1:
        root=ROOT/'results'
        assert rows==read(root/'decisions.json.gz') and doc==read(root/'score.json')
        assert all(digest(root/k)==v for k,v in read(root/'records.json').items())
    else:
        root=Path(sys.argv[1])
        save(root,'decisions.json.gz',rows)
        save(root,'score.json',doc)
        save(root,'score-time.json',dict(ns=duration))
    print('Scored paired removal',doc['keep'])
