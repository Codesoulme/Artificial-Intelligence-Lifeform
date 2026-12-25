"""Exact finite one-step oracle with free source selection and a relaxed query budget."""
from itertools import permutations,product
from fractions import Fraction as F
from collections import Counter

P=((86,86,94,77,57),(62,62,51,89,96))
RATES={'on_change':(36,4),'reverse':(4,36),'delay':(15,15),'balanced':(0,16)}
CASES={'on_change':'on_change','reverse':'reverse','delay':'delay','switch':'reverse','matched':'balanced'}
TRI=list(permutations(range(5),3))
BITS=tuple(tuple(int(j not in (0,k)) for k in (1,2,3)) for j in range(4))
CODE=[sum(x<<k for k,x in enumerate(row)) for row in BITS]
UNIT=10*100**5
DEN=12*6*40*UNIT
PRICES=[F(j,40) for j in range(81)]+[F(3),F(4),F(8)]


def joint(p):
    # Mask bits denote errors in the individual sources, before copying.
    mass=Counter()
    for mask in range(32):
        v=1
        for k,x in enumerate(p):v*=100-x if mask>>k&1 else x
        mass[mask]+=v;mass[(mask&~2)|((mask&1)<<1)]+=9*v
    assert sum(mass.values())==UNIT
    return mass


def channels(p):
    mass=joint(p);out=[]
    for triple in TRI:
        row=[0]*8
        for mask,v in mass.items():row[sum(((mask>>s)&1)<<j for j,s in enumerate(triple))]+=v
        assert sum(row)==UNIT;out.append(tuple(row))
    return out


def scores(weights,claim,old,noise,penalty):
    # All four classes have symmetric predicates. Complementing each answer is harmless.
    best=0;loss=[None]*len(PRICES)
    for row in set(noise):
        vectors=[[w*row[ans^CODE[d]] for d,w in enumerate(weights)] for ans in range(8)]
        best=max(best,sum(max(v) for v in vectors))
        if penalty and old!=claim:
            pairs=[(v[claim],sum(v)-v[claim]) for v in vectors]
            for j,p in enumerate(PRICES):
                value=sum(min(t*p.denominator,f*p.numerator) for t,f in pairs)
                if loss[j] is None or value<loss[j]:loss[j]=value
    return best,[F(x or 0,p.denominator) for x,p in zip(loss,PRICES)]


def blocks(p,case,old=0,penalty=True):
    noise=channels(p);rates=RATES[case];out=[]
    for age,msg in product(range(2),range(4)):
        w=[]
        for now in range(4):
            r=rates[int(now==old)]
            w.append((9 if now==old else 1)*(3 if msg==now else 1)*(r if age else 40-r))
        mass=sum(w)*UNIT;blank=max(w)*UNIT
        # For a stale observation, even perfect decoding only reveals a known past fact.
        fresh,loss=scores(w,msg,old,noise,penalty)
        assert blank<=fresh<=mass
        out.append((mass,blank,blank if age else fresh,fresh,loss))
    assert sum(x[0] for x in out)==DEN
    return out


def assemble(groups):
    full=DEN;empty=DEN;base=DEN;pool=[];penalties=[F(0)]*len(PRICES)
    for count,rows in groups:
        for mass,blank,raw,fresh,loss in rows:
            full+=count*fresh;empty+=count*blank;base+=count*raw
            if fresh>raw:pool.append((F(fresh-raw,mass),count*mass))
            for j,val in enumerate(loss):penalties[j]+=count*val
    budget=24*DEN;gain=0;price=F(0)
    for rate,m in sorted(pool,reverse=True):
        use=min(m,budget);gain+=use*rate;budget-=use
        if budget==0:price=rate;break
    dual=24*DEN*price+sum(m*max(0,r-price) for r,m in pool)
    assert dual==gain and empty<=base<=base+gain<=full<=96*DEN
    q=[F(x,96*DEN) for x in (empty,base,base+gain,full)]
    bound,weight=max(((v/(95*DEN)-p/40)*8,p) for v,p in zip(penalties,PRICES))
    return dict(exact=list(map(str,q)),notice=float(q[0]),none=float(q[1]),budget=float(q[2]),all=float(q[3]),
                price=str(price),miss_bound=float(bound),miss_exact=str(bound),penalty=str(weight))


def solve(tick=lambda:None,check=False):
    table={}
    for j,p in enumerate(P):
        for name in RATES:
            tick();rows=blocks(p,name);table[j,name]=rows
            if check:
                for old in (1,2,3):
                    tick();alt=blocks(p,name,old,False)
                    assert sorted(x[:4] for x in alt)==sorted(x[:4] for x in rows)
    out={}
    for case,mid in CASES.items():
        edge='on_change' if case in ('switch','matched') else case
        out[case]=assemble([(31,table[0,edge]),(16,table[0,mid]),(16,table[1,mid]),(32,table[1,edge])])
    if check:
        for name in RATES:assert all(x[0]==x[3] for x in blocks((100,)*5,name,penalty=False))
    return out
