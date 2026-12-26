"""Post-hoc inventory of paired cues already present in the T1203b training logs."""
from collections import Counter,defaultdict
import json
from analyze import OLD,STEMS,read


def inventory():
    report={}
    for stem in STEMS:
        signatures=defaultdict(list)
        for step in (24,48,72,96):
            for record in read(OLD/f'{stem}-s{step}/train.json')['records']:
                for role,(s,q,y,z) in enumerate(record['rows'][:2]):
                    assert s[-1]==q[-1] and (y==z)==(role==0)
                    signatures[tuple(s[:2]),tuple(q[:2]),y].append((q[-1],role,record['step']))
        assert len(signatures)==32
        for pairs in signatures.values():
            assert Counter((c,r) for c,r,i in pairs) in [Counter({(34,k):3,(35,1-k):3}) for k in (0,1)]
        same_step=sum(len({i for c,r,i in pairs})!=len(pairs) for pairs in signatures.values())
        report[stem]=dict(signatures=len(signatures),sameStep=same_step,observations=sum(map(len,signatures.values())))
    return report


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    print(json.dumps(inventory(),indent=2))
