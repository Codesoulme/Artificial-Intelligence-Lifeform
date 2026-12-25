"""Exact one-refresh stopping value. All probabilities are rational."""
from fractions import Fraction as F
from oracle1142 import CASES,RATES,P,PRICES,DEN,UNIT,blocks,solve


def value(events,n,check=False):
    # Each entry is (observation mass, unnormalized improvement if used now).
    assert sum(m for m,g in events)==DEN and all(g>=0 for m,g in events)
    V=[F(0)]
    for _ in range(n):V.append(sum(max(g,m*V[-1]) for m,g in events)/DEN)
    if check:
        available=F(1);gain=F(0)
        for j in reversed(range(n)):
            take=[(m,g) for m,g in events if g>=m*V[j]]
            gain+=available*sum(g for m,g in take)/DEN
            available*=1-F(sum(m for m,g in take),DEN)
        assert available==0 and gain==V[-1]
    return V[-1]


def window(p,case,n,check):
    rows=blocks(p,case);energy=[(m,F(f-r)) for m,b,r,f,l in rows]
    acc=F(n*sum(r for m,b,r,f,l in rows),DEN)+value(energy,n,check)
    # First 4 entries fresh. Then stale old-claim and three other claims.
    losses=[]
    for j,price in enumerate(PRICES):
        gains=[];base=0
        for i,(mass,blank,raw,fresh,loss) in enumerate(rows):
            if i<=4:cost=loss[j]
            else:
                true=3*RATES[case][0]*UNIT
                cost=min(F(true),price*(mass-true))
            gains.append((mass,cost-loss[j]));base+=cost
        losses.append(n*base/DEN-value(gains,n,check))
    return acc,losses


def evaluate(tick=lambda:None,check=False):
    cache={};out={};relax=solve(tick)
    for c,mid in CASES.items():
        edge='on_change' if c in ('switch','matched') else c
        total=F(1);cost=[F(0)]*len(PRICES)
        for repeats,key in [(1,(0,edge,3)),(7,(0,edge,4)),(4,(0,mid,4)),(4,(1,mid,4)),(8,(1,edge,4))]:
            if key not in cache:
                tick();cache[key]=window(P[key[0]],key[1],key[2],check)
            a,l=cache[key];total+=repeats*a
            for j,x in enumerate(l):cost[j]+=repeats*x
        acc=total/96;previous=relax[c];cap=F(previous['exact'][2]);assert F(previous['exact'][1])<=acc<=cap
        lower,price=max(((v/95-p/40)*8,p) for v,p in zip(cost,PRICES))
        assert lower>=F(previous['miss_exact']) and lower<=1
        out[c]=dict(current=float(acc),exact=str(acc),cost=float(cap-acc),miss_bound=float(lower),miss_exact=str(lower),
                    penalty=str(price),incompatible=lower>F(1,10),weighted_loss=str(cost[PRICES.index(price)]/95))
    return out

if __name__=='__main__':
    import json
    if not __debug__:raise SystemExit('Enable assertions')
    print(json.dumps(evaluate(check=True),sort_keys=True,indent=2))
