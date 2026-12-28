"""Fixed, synthetic T1268 stream. Never returns a future receipt to the learner."""
from itertools import permutations


def rules(earlier):
    triples=list(permutations(range(4),3))
    old={tuple(z[:3]):tuple(z[3:]) for z in earlier}
    assert len(old)==24
    result=[]
    for n in range(16):
        a=triples[(7*n+3)%24]
        options=[b for b in triples if b not in {a,tuple((x+1)%4 for x in a),old[a]}]
        assert len(options)==21
        result.append(a+options[(11*n+5)%21])
    assert len(set(result))==16
    return result


def layout(e):
    a,b=((18,26),(19,24))[e]
    x=[[16+(a+d)%4,b,34] for d in (1,3,2)]
    y=[[a,24+(b+d)%4,35] for d in (2,1,3)]
    return [[a,b,34],[a,b,35]]+x+y


def position(j,cue,t):
    k,half=divmod(t,2)
    e=(half+j//4)%2
    if k<6:
        pattern=('XYYXXY','XXYYYX')[e]
        side=(cue+(pattern[k]=='Y'))%2
        pos=pattern[:k].count(pattern[k])
    else:
        side=(j+e+(k==9))%2
        pos=(j//2+e+2*(k==9))%3
    return 6*e+3*side+pos


def feedback(j,slot,t,table):
    e,a=divmod(slot,6)
    s,p=divmod(a,3)
    original=table[8*e+j][3*s:3*s+3]
    if t//2 in (6,9):
        return 6-sum(original)
    if t//2==7:
        return original[(p+1)%3]
    return original[p]
