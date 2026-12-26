"""Read-only paired answer changes. No training or model imports."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path


def top(z):return z.index(max(z))


def probability(z,k):
    return 1/sum(math.exp(v-z[k]) for v in z)


def inspect(root,batch):
    pairs=[('fast','frozen'),('oneFast','oneFrozen'),('joint','off'),('hint','swap'),('shift','fast')]
    rows={a+'-'+b:[Counter() for _ in range(6)] for a,b in pairs}
    examples={};directions=Counter()
    for i in range(8):
        data=json.loads(gzip.decompress((root/f'b{batch}-world-{i}/trace.json.gz').read_bytes()))
        for c in data['cases']:
            w=c['world'];r=c['results']
            for a,b in pairs:
                for step,(x,y) in enumerate(zip(r[a]['snapshots'],r[b]['snapshots'],strict=True)):
                    row=rows[a+'-'+b][step]
                    assert x['n']==y['n']
                    for j,(new,old,label) in enumerate(zip(x['new'],y['new'],w['labels'],strict=True)):
                        before,after=top(old),top(new)
                        # For the intervention score both against the rotated answer,
                        # including the unshifted policy as its counterfactual control.
                        target=(label+int(a=='shift'))%4
                        if before==after:key='sameRight' if after==target else 'sameWrong'
                        elif after==target:key='fix'
                        elif before==target:key='break'
                        else:key='wrongToWrong'
                        row[key]+=1
                        if step==5 and a=='fast' and before!=after:directions[f'{before}-{after}']+=1
                        row['changed']+=before!=after
                        row['movesOne']+=after==(before+1)%4
                        row['hitBoth']+=after==target and before==label
                        row['deltaProb']+=probability(new,target)-probability(old,target)
                        row['differentScores']+=new!=old
                        if step==5 and a=='fast' and key in ('fix','break','wrongToWrong') and key not in examples:
                            examples[key]=dict(seed=w['seed'],axis=w['axis'],index=j,question=w['test'][j],
                                reference=old,observed=new,before=before,after=after,label=target)
    for series in rows.values():
        for row in series:
            for k in ('fix','break','wrongToWrong','sameRight','sameWrong'):row[k]+=0
            assert row['changed']==row['fix']+row['break']+row['wrongToWrong']
            assert row['changed']+row['sameRight']+row['sameWrong']==128
            row['deltaProb']/=128
    return dict(batch=batch,changes=rows,examples=examples,directions=directions)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('root',type=Path)
    folder=cli.parse_args().root
    print(json.dumps([inspect(folder,b) for b in (0,1)],allow_nan=False,indent=2))
