"""Independent post-hoc check of the sign and magnitude of the final score margins."""
from pathlib import Path
import argparse,json,statistics
from audit import load,PREV,STORE,MODES,best


def describe(root):
    report={}
    for s in (282000,283000):
        for m in MODES:
            for c in (34,35):
                key=f'{s}-{m}-c{c}';src=PREV if m=='exclude' else root
                trace=load(src/key/'trace.json.gz');pairs={}
                for b in trace['batches']:
                    for v in b['rows']:
                        for j in (1,2):
                            x,y,t=v['queries'][j];assert t==c
                            if (y-x)%4==(0 if s==282000 else 2):continue
                            r=v['receipt'];a,z=v['frozen'][j],v['after'][j]
                            def margin(scores):return min(scores[r]-q for i,q in enumerate(scores) if i!=r)
                            k=(x,y,t,r);role='R' if j==36-c else 'U'
                            group=pairs.setdefault(k,{})
                            assert role not in group
                            group[role]=[margin(a),margin(z),best(a),best(z)]
                rows=[]
                for q,v in sorted(pairs.items()):
                    a,b,f,r=v['R'];x,y,g,u=v['U'];assert f==g and abs(a-x)<=2e-4
                    rows.append(dict(key=list(q),beforeR=a,beforeU=x,afterR=b,afterU=y,
                        gap=b-y,contrast=(b-a)-(y-x),winner=f,related=r,other=u))
                assert len(rows)==48
                def count(test):return sum(test(v) for v in rows)
                report[key]=dict(rows=rows,raw=count(lambda v:v['gap']>0),adjusted=count(lambda v:v['contrast']>0),
                   above=count(lambda v:v['afterU']>=0 and v['afterR']>=0),below=count(lambda v:v['afterR']<0 and v['afterU']<0),
                   crosses=count(lambda v:v['afterR']>=0>v['afterU']),backward=count(lambda v:v['afterU']>=0>v['afterR']),
                   ties=count(lambda v:0 in (v['afterR'],v['afterU'])),
                   minGap=min(v['gap'] for v in rows),maxBeforeGap=max(abs(v['beforeR']-v['beforeU']) for v in rows),
                   medianGap=statistics.median(v['gap'] for v in rows),
                   medianPrior=statistics.median(abs(v['beforeR']) for v in rows))
    return report


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path,nargs='?',default=STORE)
    print(json.dumps(describe(cli.parse_args().root),allow_nan=False,indent=2))
