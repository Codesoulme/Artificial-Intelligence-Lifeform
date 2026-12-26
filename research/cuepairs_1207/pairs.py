"""Mirror negatives across cues without changing the offline row multiset."""
import sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
EX=HERE.parent/'exclusion_1203'
sys.path.insert(0,str(EX))
from schedule import SEEDS,schedule

METHODS=('ordinary','paired','rank')


def plans(seed):
    normal=schedule(seed);mirror=[]
    for pos,neg,old in normal:
        s,q,y,z=pos;other=69-q[2]
        mirrored=(s[:2]+(other,),q[:2]+(other,),y,neg[3])
        mirror.append((pos,mirrored,old))
    assert len(mirror)==len(normal)==96
    for j in range(3):assert Counter(x[j] for x in normal)==Counter(x[j] for x in mirror)
    for pos,neg,old in mirror:
        s,q,y,z=pos;u,v,r,w=neg
        assert s[:2]==u[:2] and q[:2]==v[:2] and s[2]==q[2]==69-u[2]==69-v[2]
        assert y==z==r!=w and s[s[2]-34]==q[s[2]-34] and u[u[2]-34]!=v[u[2]-34]
    return dict(ordinary=normal,paired=mirror,rank=mirror)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    for seed in SEEDS:print(seed,{m:len(s) for m,s in plans(seed).items()})
