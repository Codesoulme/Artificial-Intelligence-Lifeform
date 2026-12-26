"""Post-hoc checks of query/receipt exposure and class margins on the fixed archive."""
import argparse
from collections import Counter
from pathlib import Path
import json
from score import read, answer, score


def gap(z):
    ordered=sorted(z,reverse=True)
    return ordered[0]-ordered[1]


def inspect(root):
    output={}
    for batch in score(root):
        seed=batch['seed']
        for m in ('paired','mixed'):
            seen=Counter()
            for n in (24,48,72,96):
                data=read(root/f'{seed}-{m}-s{n}/train.json')
                for r in data['records']:
                    for p,q,y,z in r['rows'][:2]:
                        seen[tuple(q),y]+=1
                        assert y!=q[1]-24
                        assert z in (y,(2*y-q[1]+24)%4)
            assert len(seen)==96 and set(seen.values())=={2}
            for cue in (34,35):
                key=f'{seed}-{m}-c{cue}'
                trace=read(root/key/'trace.json.gz')
                branches={(tuple(r['question']),r['receipt']):r for part in trace['batches'] for r in part['rows']}
                groups={'seen':Counter(),'unseen':Counter()}
                changes=[];margins=[]
                for c in batch['results'][str(cue)][m]['cases']:
                    q=tuple(c['query']);y=c['receipt']
                    group='seen' if (q,y) in seen else 'unseen'
                    counts=groups[group];counts['n']+=1
                    adopted=c['related']==y; excluded=c['other']!=y
                    counts['joint']+=adopted and excluded
                    counts['adopt']+=adopted
                    counts['repeat']+=not excluded
                    counts['diff']+=c['related']!=c['other']
                    vectors=[]
                    for s,k in zip(c['supports'],('related','other'),strict=True):
                        r=branches[tuple(s),y]
                        z=r['after'][r['queries'].index(list(q))]
                        assert answer(z)==c[k]
                        vectors.append(z)
                    margins.append(min(map(gap,vectors)))
                    if c['related']!=c['other']:
                        changes.append(dict(case=c,group=group,joint=adopted and excluded,vectors=vectors,
                                            minMargin=margins[-1]))
                assert groups['seen']['n']==48 and groups['unseen']['n']==16
                output[key]=dict(groups=groups,changes=changes,smallest=min(margins),
                                 insideTolerance=sum(v<=.0002 for v in margins))
    return output


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parent/'results')
    print(json.dumps(inspect(cli.parse_args().root),indent=2,allow_nan=False))
