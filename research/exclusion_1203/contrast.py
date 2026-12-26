"""Post-hoc score contrast on the same held queries, without changing any prediction."""
import argparse
import json
from pathlib import Path
from statistics import median
from evaluate import evaluate,read,METHODS


def margin(z,y):return z[y]-max(v for j,v in enumerate(z) if j!=y)


def contrasts(root):
    records={}
    for batch in evaluate(root):
        for cue,pair in batch['results'].items():
            for method in METHODS:
                key=f"{batch['seed']}-{method}-c{cue}"
                block=read(root/key/'trace.json.gz')
                streams={(tuple(r['question']),r['receipt']):r for p in block['batches'] for r in p['rows']}
                rows=[]
                for r in pair[method]['cases']:
                    if not r['held']:continue
                    q=r['query'];y=r['receipt'];changes=[];before=[]
                    for s in r['supports']:
                        row=streams[tuple(s),y];i=row['queries'].index(q)
                        start=margin(row['frozen'][i],y);end=margin(row['after'][i],y)
                        before.append(start);changes.append(end-start)
                    rows.append(dict(query=q,receipt=y,before=before,changes=changes,difference=changes[0]-changes[1]))
                d=[x['difference'] for x in rows];assert len(d)==48
                records[key]=dict(n=len(d),higher=sum(v>0.0004 for v in d),lower=sum(v<-.0004 for v in d),
                    near=sum(abs(v)<=.0004 for v in d),median=median(d),medianAbs=median(map(abs,d)),
                    medianShift=median([abs(v) for r in rows for v in r['changes']]),examples=rows)
    return records


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parent/'results')
    print(json.dumps(contrasts(cli.parse_args().root),indent=2,allow_nan=False))
