"""T1203. Counterbalanced lesson triples shared across both loss conditions."""
from collections import Counter, defaultdict
from random import Random

SEEDS=(282000,283000)
METHODS=('full','exclude')


def schedule(seed):
    offset=2*SEEDS.index(seed)
    rng=Random(seed+1203)
    pairs=[]
    for axis in (0,1):
        def word(i,j):return (16+i,24+(j+offset)%4,34+axis)
        for i in range(4):
            q=word(i,i)
            neg,pos=(word(i^1,i),word(i,i^1))[::1-2*axis]
            for y in range(4):
                for z in range(4):
                    if z!=y:pairs.append(((pos,q,y,y),(neg,q,y,z)))
    rng.shuffle(pairs)
    cols=[[(16+j//4,24+j%4,32) for _ in range(6) for j in rng.sample(range(16),16)] for _ in range(2)]
    steps=[(p,n,(a,b,a[1]-24,b[1]-24)) for (p,n),a,b in zip(pairs,*cols,strict=True)]
    check(steps)
    return steps


def check(steps):
    assert len(steps)==96
    labels=defaultdict(Counter)
    roles=[Counter(),Counter()]
    queries=Counter()
    for positive,negative,old in steps:
        assert positive[1:3]==negative[1:3]
        for r,(s,q,y,z) in enumerate((positive,negative)):
            a=q[2]-34
            assert s[2]==q[2] and a in (0,1) and 0<=y<4 and 0<=z<4
            assert (s[a]==q[a])==(y==z)==(r==0)
            assert sorted(abs(j-k) for j,k in zip(s,q))==[0,0,1]
            roles[r][s,y]+=1
            if r:labels[s,q,y][z]+=1
            else:queries[q,y]+=1
        assert old[0][2]==old[1][2]==32 and old[2:]==(old[0][1]-24,old[1][1]-24)
    assert roles[0]==roles[1] and len(labels)==len(queries)==32
    assert set(queries.values())=={3} and len({q for q,y in queries})==8
    for (s,q,y),counts in labels.items():assert counts==Counter(z for z in range(4) if z!=y)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    for seed in SEEDS:print(seed,len(schedule(seed)),'balanced steps')
