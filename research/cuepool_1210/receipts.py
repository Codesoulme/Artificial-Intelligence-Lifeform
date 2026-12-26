"""Predefined read-only comparison over all four receipts at identical inputs."""
from pathlib import Path
import argparse,json
from evaluate import REF,STORE,METHODS,SEEDS,read,answer


def inventory(root):
    results={}
    for seed in SEEDS:
        for mode in METHODS:
            for cue in (34,35):
                name=f'{seed}-{mode}-c{cue}';trace=read((REF if mode=='exclude' else root)/name/'trace.json.gz')
                entries={}
                for b in trace['batches']:
                    for r in b['rows']:
                        s=r['question'];y=r['receipt'];axis=cue-34
                        for q,z in zip(r['queries'][:3],r['after'][:3]):
                            k='same' if q==s else 'related' if s[axis]==q[axis] else 'other'
                            d=entries.setdefault(tuple(q),dict(same={},related={},other={}))
                            assert y not in d[k];d[k][y]=answer(z)
                coords=[]
                for q,d in sorted(entries.items()):
                    held=(q[1]-q[0])%4!=(0 if seed==282000 else 2)
                    rows={k:[values[i] for i in range(4)] for k,values in d.items()}
                    successes=[y for y in range(4) if rows['related'][y]==y!=rows['other'][y]]
                    coords.append(dict(query=q,held=held,passes=successes,**rows))
                assert len(coords)==16
                stats={}
                for tag,held in [('held',True),('trained',False)]:
                    group=[v for v in coords if v['held']==held]
                    def varied(key):return sum(len(set(v[key]))>1 for v in group)
                    stats[tag]=dict(n=len(group),same=varied('same'),related=varied('related'),other=varied('other'),
                       either=sum(len(set(v['related']))+len(set(v['other']))>2 for v in group),
                       correctAll=sum(v['related']==[0,1,2,3] for v in group),
                       fixedPasses=sum(len(v['passes']) for v in group if len(set(v['related']))==len(set(v['other']))==1))
                results[name]=dict(coords=coords,**stats)
    return results


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path,nargs='?',default=STORE)
    print(json.dumps(inventory(p.parse_args().root),indent=2,allow_nan=False))
