"""Additional descriptive paired counts, never used for fitting or acceptance."""
from pathlib import Path
import json,argparse,statistics
from scoreboard import HERE,read


def describe(root):
    out={}
    for s in (282000,283000):
        for arm in ('constant','cue'):
            for c in (34,35):
                key=f'{s}-{arm}-c{c}';data=read(root/key/'trace.json.gz')
                pairs={};changes=[0]*4;effects=[]
                for batch in data['batches']:
                    for v in batch['rows']:
                        y=v['receipt']
                        for i,(q,b,a) in enumerate(zip(v['queries'],v['disabled'],v['after'],strict=True)):
                            winner=lambda z:z.index(max(z))
                            tag=0 if not i else 3 if i>=3 else 1 if v['question'][c-34]==q[c-34] else 2
                            changes[tag]+=winner(a)!=winner(b)
                            if tag not in (1,2) or (q[1]-q[0])%4==(0 if s==282000 else 2):continue
                            def margin(z):return z[y]-max(z[:y]+z[y+1:])
                            group=pairs.setdefault((*q,y),{})
                            assert tag not in group
                            group[tag]=[winner(b),winner(a),margin(b),margin(a)]
                examples=[]
                for k,group in sorted(pairs.items()):
                    y=k[3];r=group[1];u=group[2]
                    examples.append(dict(key=k,before=r[0]==y!=u[0],active=r[1]==y!=u[1],
                                         related=r,other=u,offGap=r[2]-u[2],gap=r[3]-u[3]))
                assert len(examples)==48
                coords=[examples[i:i+4] for i in range(0,48,4)]
                assert all([r['key'][3] for r in a]==list(range(4)) for a in coords)
                out[key]=dict(rows=examples,changes=changes,positive=sum(r['gap']>0 for r in examples),
                        median=statistics.median(r['gap'] for r in examples),
                        offMedian=statistics.median(r['offGap'] for r in examples),
                        varied=sum(len({r['related'][1] for r in a})>1 for a in coords),
                        allFour=sum(all(r['active'] for r in a) for a in coords))
    return out


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path,nargs='?',default=HERE/'results')
    print(json.dumps(describe(cli.parse_args().root),indent=2,sort_keys=True,allow_nan=False))
