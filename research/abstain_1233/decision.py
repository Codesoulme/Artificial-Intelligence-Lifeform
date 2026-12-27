"""T1233 external readout. One query at a time, with no receipt or group metadata."""
from math import exp,isfinite

MODES=('gap','always','hold','uniform','confidence')


def select(scores,scope,personal,energy):
    assert len(scores)==len(energy)==4 and all(map(isfinite,(*scores,*energy)))
    assert min(energy)>=0 and (not personal or scope)
    winner=scores.index(max(scores))
    w=[exp(x-max(scores)) for x in scores]
    p=[x/sum(w) for x in w]
    a,b,*_=sorted(energy)
    gap=(b-a)/sum(energy) if sum(energy) else 0.
    eligible=bool(scope and not personal)
    decisions={}
    for mode in MODES:
        answer=True
        if eligible:
            if mode=='gap':answer=gap>=.125
            if mode=='hold':answer=False
            if mode=='confidence':answer=max(p)>=.5
        flat=not answer or (mode=='uniform' and eligible)
        decisions[mode]=(winner if answer else None,[.25]*4 if flat else p)
    return gap,decisions
