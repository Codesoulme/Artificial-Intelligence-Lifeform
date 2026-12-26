"""Generate and audit the identical training rows used under two schedules."""
from collections import Counter, defaultdict
from random import Random

SEEDS = (280000,281000)
METHODS = ('paired','mixed')


def words(index,cue):
    return (16+index//4,24+index%4,cue)


def move(question,axis,amount):
    x = list(question)
    x[axis] = x[axis]//4*4+(x[axis]+amount)%4
    return tuple(x)


def schedules(seed):
    assert seed in SEEDS
    rng=Random(seed+1202)
    groups=defaultdict(list)
    pairs=[]
    for a in (0,1):
        for j in range(16):
            q=words(j,34+a)
            for d in (1,2,3):
                y=(j+d)%4
                z=(y+d)%4
                pos=(move(q,1-a,rng.choice((-1,1))),q,y,y)
                neg=(move(q,a,rng.choice((-1,1))),q,y,z)
                groups[a,y,z].append(len(pairs))
                pairs.append((pos,neg))
    alt={}
    for indices in groups.values():
        assert len(indices)==4
        shift=rng.randrange(1,4)
        alt.update(zip(indices,indices[shift:]+indices[:shift]))
    order=rng.sample(range(96),96)
    cols=[[words(i,32) for _ in range(6) for i in rng.sample(range(16),16)] for _ in range(2)]
    plans={m:[] for m in METHODS}
    for j,i in enumerate(order):
        p,q=cols[0][j],cols[1][j]
        old=(p,q,p[1]-24,q[1]-24)
        for m in METHODS:
            plans[m].append((pairs[i][0],pairs[i if m=='paired' else alt[i]][1],old))
    check(plans)
    return plans


def check(plans):
    paired,mixed=(plans[k] for k in METHODS)
    assert len(paired)==len(mixed)==96
    assert Counter(row for step in paired for row in step)==Counter(row for step in mixed for row in step)
    for x,y in zip(paired,mixed,strict=True):
        assert x[0]==y[0] and x[2]==y[2] and x[1][2:]==y[1][2:]
        assert x[0][1]==x[1][1] and y[0][1]!=y[1][1]
        for step in (x,y):
            assert step[0][2]==step[1][2] and step[0][1][2]==step[1][1][2]
            for index,(p,q,receipt,target) in enumerate(step):
                assert p[2]==q[2]
                if index==2:
                    assert p[2]==32 and receipt==p[1]-24 and target==q[1]-24
                    continue
                a=q[2]-34
                assert a in (0,1) and (p[a]==q[a])==(receipt==target)==(index==0)
                assert sorted(abs(p[k]-q[k])%4 for k in (0,1)) in ([0,1],[0,3])
                assert all(move(p,k,2)!=q for k in (0,1))
    assert set(Counter((s[0][1][2],s[0][2],s[1][3]) for s in paired).values())=={4}
    assert len(set(s[0][1] for s in paired))==32


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    for seed in SEEDS:
        plans=schedules(seed)
        print(seed, 'same sample multiset, 96 matched targets, no held-out pairs')
