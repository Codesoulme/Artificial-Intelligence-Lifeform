"""Paired synthetic histories and three independent coordinate layouts."""
from itertools import permutations
from random import Random


def curriculum():
    from successive_1250 import probe as a
    from shift_1254 import probe as b
    triples=list(permutations(range(4),3))
    old=[dict(a.old31()),dict(a.old34())]
    for fn in (a.prior_pairs,a.pairs45,a.pairs48,a.curriculum,b.curriculum):
        old.append({r[:3]:r[3:] for r in fn()})
    rng=Random(126300)
    allowed={}
    for x in triples:
        blocked={x,tuple((i+1)%4 for i in x),*(d[x] for d in old)}
        allowed[x]=[y for y in triples if y not in blocked]
        rng.shuffle(allowed[x])
    match={}
    def place(x,used):
        for y in allowed[x]:
            if y in used:
                continue
            used.add(y)
            if y not in match or place(match[y],used):
                match[y]=x
                return True
        return False
    for x in triples:
        if not place(x,set()):
            raise ValueError('incomplete matching')
    paired=[match[y]+y for y in triples]
    rng.shuffle(paired)
    assert len({z[:3] for z in paired})==len({z[3:] for z in paired})==24
    assert all(z[3:] in allowed[z[:3]] for z in paired)
    return paired


def layout(block):
    x,y=((16,24),(17,26),(18,27))[block]
    items=[[16+(x+d)%4,y,34] for d in (2,3,1)]+[[x,24+(y+d)%4,35] for d in (3,1,2)]
    return [[x,y,34],[x,y,35]]+items


def schedule(n,cue):
    seen=[0,0]
    seq=[]
    for letter in ('XXYXYY','XYYXYX','XYXYYX')[n//8]:
        side=(cue+(letter=='Y'))%2
        seq.append(3*side+seen[side])
        seen[side]+=1
    s=(n+1)%2
    p=(n//2+n//8)%3
    return seq+[3*s+p,3*s+(p+2)%3,3*(1-s)+(p+1)%3]


def feedback(n,slot,step,rule,cue):
    start=3*(slot//3)
    if step<6 and slot==schedule(n,cue)[6]:
        return rule[start+(slot+1)%3]
    if step>=7:
        return 6-sum(rule[start:start+3])
    return rule[slot]
