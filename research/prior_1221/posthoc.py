"""Recount which class gained the most, after the primary decision was frozen."""
from collections import Counter
from pathlib import Path
import json,gzip

ROOT=Path(__file__).resolve().parent/'results'


def recount():
    if not __debug__:raise SystemExit('enable assertions')
    detail=json.loads((ROOT/'posthoc.json').read_bytes())
    score=json.loads((ROOT/'score.json').read_bytes())
    stats=Counter()
    for key,records in detail.items():
        seed,c=key.split('-')
        trace=json.loads(gzip.decompress((ROOT/f'{seed}-protected-c{c}/trace.json.gz').read_bytes()))
        rows=[r for b in trace['batches'] for r in b['rows']]
        cases=score['results'][seed]['methods']['protected'][c]['cases']
        check={(tuple(r['query']),r['receipt']):r for r in cases if r['held']}
        for r in records:
            q=r['query'];y=r['receipt'];expected=check.pop((tuple(q),y))
            for side in ('related','other'):
                j=36-int(c) if side=='related' else int(c)-33
                x,=[u for u in rows if u['receipt']==y and u['queries'][j]==q]
                z=x['after'][j];v=x['frozen'][j]
                lead=min((z[y]-v[y])-(z[i]-v[i]) for i in range(4) if i!=y)
                answer=z.index(max(z))
                assert answer==expected[side] and r[side]==dict(answer=answer,gainLead=lead)
                stats[side+'Gain']+=lead>0
                stats[side+'Answer']+=answer==y
                if side=='related' and answer!=y:stats[seed+'Miss'+str(y)]+=1
            stats['joint']+=r['related']['answer']==y!=r['other']['answer']
        assert not check and len(records)==48
    assert len(detail)==4
    return dict(stats)


if __name__=='__main__':print(recount())
