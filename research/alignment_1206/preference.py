"""Post-hoc description. Compare both cues on the same held coordinates, without fitting."""
import argparse,json
from pathlib import Path
from analyze import STORE,ARMS,STEMS,LAYERS,read


def preference(score):
    data=score['conditions'];out={}
    for stem in STEMS:
        if not all(f'{stem}-c{c}' in data for c in (34,35)):continue
        group={}
        for arm in ARMS:
            for layer in LAYERS:
                pairs=[];counts=dict(follows=0,reversed=0,alwaysA=0,alwaysB=0,ambiguous=0)
                a,b=[data[f'{stem}-c{c}']['arms'][arm]['cases'] for c in (34,35)]
                for x,y in zip(a,b,strict=True):
                    assert x['query'][:2]==y['query'][:2] and x['held']==y['held'] and x['receipt']==y['receipt']
                    assert [v[:2] for v in x['supports']]==[v[:2] for v in reversed(y['supports'])]
                    if not x['held'] or x['receipt']!=0:continue
                    p,q=x['angles'][layer]['pre'];r,s=y['angles'][layer]['pre']
                    gaps=[p-q,r-s];u,v=gaps
                    if min(abs(u),abs(v))<=.0001:kind='ambiguous'
                    elif u>0:kind='follows' if v>0 else 'alwaysA'
                    else:kind='alwaysB' if v>0 else 'reversed'
                    counts[kind]+=1;pairs.append(dict(coordinate=x['query'][:2],gaps=gaps,kind=kind))
                assert len(pairs)==sum(counts.values())==12
                group[arm+'-'+layer]=dict(counts=counts,pairs=pairs)
        out[stem]=group
    return out


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('score',type=Path,nargs='?',default=STORE/'score.json')
    print(json.dumps(preference(read(p.parse_args().score)),indent=2,allow_nan=False))
