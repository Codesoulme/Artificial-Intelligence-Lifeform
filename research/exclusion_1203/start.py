"""T1203b exploratory preflight. Keep the original failed gate visible."""
from pathlib import Path
from time import perf_counter_ns
import sys
import math
import numpy as np
from diagnose import diagnose
from fit import prior,fast190,fingerprint,old,save,stop,SEEDS


def prepare(dest,seed):
    stop();begin=perf_counter_ns();fast190.enable();data=diagnose(seed)
    cases=data['byLabel']
    norm=math.hypot(*(r['norm'] for r in cases))
    effect=math.hypot(*(r['norm']*r['diff'] for r in cases))/norm
    shift=min(r['shift'] for r in cases[1:])
    assert min(effect,shift)>1e-4 and data['old']>=15 and data['sameExclusion'] and data['unchanged']
    assert len(cases)==3 and {row['z'] for row in cases}==set(range(4))-{data['first'][1][2]}
    p,curve=prior.train(seed);scores,n=old(p)
    assert fingerprint(p)==data['initial'] and n==data['old']
    data.update(diff=effect,shift=shift,same=data['sameExclusion'],amendedPass=True)
    dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'check.json',data)
    m,v=({k:np.zeros_like(a) for k,a in p.items()} for _ in range(2))
    save(dest,p,m,v,dict(seed=seed,method='base',end=0,warm=curve,old=scores),begin)
    print(seed,'original',data['passed'],'pooled',effect,'shift',shift,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    seed=int(sys.argv[2]);assert seed in SEEDS
    prepare(Path(sys.argv[1]),seed)
