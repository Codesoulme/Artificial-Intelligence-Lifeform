"""Recompute triggers by pairwise distances, matching old to new in reverse."""
from boundary import trace,check,save,HERE
import json,sys,math
from pathlib import Path


def recount():
    allrows={};stats={};passed=True
    for seed in (282000,283000):
        for cue in (34,35):
            for mode in ('constant','cue'):
                check();src=trace(f'{seed}-{mode}-c{cue}')
                db={tuple(x['question']+[x['receipt']]):x for b in src['batches'] for x in b['rows']}
                assert len(db)==64
                for name,f in [(mode+'Off','disabled'),(mode,'after')]:
                    label=f'{seed}-{name}-c{cue}'
                    rows=[];allrows[label]=rows
                    for key,r in sorted(db.items()):
                        a,b,c,y=key
                        def gaps(i):
                            d=[v-w for v,w in zip(r[f][i],r['frozen'][i],strict=True)]
                            return [v-w for j,v in enumerate(d) for w in d[:j]]
                        s=gaps(0);assert math.hypot(*s)>2e-5
                        def active(i):
                            q=gaps(i)
                            return math.dist(q,s)<math.hypot(*q)
                        facts=[];mapping={}
                        for j in range(16):
                            x,z=16+j//4,24+j%4;idx=j+3;old=active(idx)
                            assert r['queries'][idx]==[x,z,32]
                            mask=int(x==a)+2*int(z==b)
                            k=('neither','chosen' if c==34 else 'other','other' if c==34 else 'chosen','both')[mask]
                            best=lambda u:max(range(4),key=u.__getitem__)
                            assert best(r['frozen'][idx])==j%4
                            facts.append([k,old,y!=j%4,best(r[f][idx])!=j%4])
                            if (x,z) in [(a,b),(a^2,b),(a,b^2)]:
                                pos=r['queries'].index([x,z,c]);assert pos<3
                                tag={'both':'same','chosen':'related','other':'unrelated'}[k]
                                mapping[tag]=f'{int(active(pos))}{int(old)}'
                        assert len(mapping)==3
                        rows.append(dict(key=list(key),old=facts,switch=mapping))
                    groups={};pairs={}
                    for k in ['both','chosen','other','neither']:
                        selected=[v for r in rows for v in r['old'] if v[0]==k]
                        groups[k]=dict(n=len(selected),trigger=sum(v[1] for v in selected),
                                       conflict=sum(v[1] and v[2] for v in selected),damage=sum(v[3] for v in selected))
                    for k in ['same','related','unrelated']:
                        codes=[r['switch'][k] for r in rows];pairs[k]={x:codes.count(x) for x in ('00','01','10','11')}
                    plus=sum(v[1] for r in rows for v in r['old'] if v[0] in ('both','chosen'))
                    minus=sum(v[1] for r in rows for v in r['old'] if v[0] in ('other','neither'))
                    both=sum(r['switch'][k]=='11' for r in rows for k in ('same','related'))
                    ok=plus/256-minus/768>=.2 and both>=32
                    if name=='cue' and not ok:passed=False
                    stats[label]=dict(groups=groups,pairs=pairs,plus=plus,minus=minus,both=both,concentrated=ok)
    return allrows,dict(stats=stats,consistent=passed)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    folder=Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results'
    rows,doc=recount()
    for k,r in [('rows',rows),('summary',doc)]:assert r==json.loads((folder/(k+'.json')).read_bytes())
    print('verified 16384 old probes and 3072 task changes',doc['consistent'])
    if len(sys.argv)>2:save(Path(sys.argv[1]),rows,doc)
