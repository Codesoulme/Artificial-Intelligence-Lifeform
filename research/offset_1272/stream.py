"""Three pairs of tasks with aligned or shifted query positions."""
from itertools import permutations


def rules():
    choices=list(permutations(range(4),3))
    return [choices[(5*k+7)%24] for k in range(48)]


def layout(e,cue):
    a=16+e
    b=24+e
    d=b+cue-34
    x=[[16+(a+i)%4,b,34] for i in (2,3,1)]
    y=[[a,24+(d+i)%4,35] for i in (1,3,2)]
    return [[a,b,34],[a,d,35]]+x+y


def position(j,t):
    g=(5*t+j)%6
    return 3*g+(min(t//6,3)+j+g)%3


def feedback(j,slot,t,table):
    g,p=divmod(slot,3)
    return table[6*j+g][(p+int(24<=t<30))%3]
