"""Descriptive only. Split common receipt response from support-dependent change."""
import argparse,json,math,statistics
from pathlib import Path
from evaluate import REF,STORE,SEEDS,METHODS,answer,read


def margin(z,y):return z[y]-max(z[:y]+z[y+1:])


def describe(root):
    result={}
    for seed in SEEDS:
        for mode in METHODS:
            for cue in (34,35):
                key=f'{seed}-{mode}-c{cue}'
                trace=read((REF if mode=='exclude' else root)/key/'trace.json.gz')
                by={}
                for b in trace['batches']:
                    for r in b['rows']:
                        s=r['question'];y=r['receipt'];axis=cue-34
                        for j in (1,2):
                            q=r['queries'][j];role='R' if q[axis]==s[axis] else 'U'
                            if (q[1]-q[0])%4==(0 if seed==282000 else 2):continue
                            bucket=by.setdefault((*q,y),{})
                            assert role not in bucket
                            bucket[role]=(r['frozen'][j],r['after'][j])
                cases=[]
                for coords,pair in sorted(by.items()):
                    y=coords[-1];(fr,r),(fu,u)=pair['R'],pair['U']
                    assert answer(fr)==answer(fu) and max(abs(x-z) for x,z in zip(fr,fu))<=1e-4
                    a=margin(r,y)-margin(fr,y);b=margin(u,y)-margin(fu,y)
                    cases.append(dict(key=list(coords),related=a,other=b,common=(a+b)/2,contrast=a-b,
                                      separation=margin(r,y)-margin(u,y),changed=answer(r)!=answer(u)))
                assert len(cases)==48
                def median(k):return statistics.median(abs(r[k]) for r in cases)
                result[key]=dict(cases=cases,common=median('common'),contrast=median('contrast'),
                    favorable=sum(r['contrast']>0 for r in cases),different=sum(r['changed'] for r in cases))
    return result


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',nargs='?',type=Path,default=STORE)
    print(json.dumps(describe(cli.parse_args().root),allow_nan=False,indent=2))
