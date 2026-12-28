"""Seal source questions before revealing any individual provenance answer."""
from pathlib import Path
import sys
from train import (read,save,learn,tasks,advance,np,fingerprint,estimate,
                   reliability,priority)


def run(dest,seed,fit):
    theta=learn(int(seed))
    history,_,cases=tasks(fit)
    _,state=advance(history,theta)
    p=reliability(theta,state)
    records={}
    for case,(x,_,sample) in cases.items():
        r=estimate(theta,sample)
        same=x[:,0]==x[:,1]
        orders=priority(p,same,r)
        assert all(sorted(v)==np.flatnonzero(same).tolist() for v in orders.values())
        records[case]=dict(rate=r,orders=orders)
    save(dest,seed+'.json.gz',dict(theta=theta,state=state,checksum=fingerprint(state),records=records))
    print('Locked source questions',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
