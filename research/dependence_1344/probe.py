"""Seal source selection and old paired history without current answers."""
from pathlib import Path
import sys
from train import (read,save,prepare,choose,joint,update,fingerprint,np)


def run(dest,seed,fit):
    policy,model=prepare(int(seed))
    records={}
    for k,u in zip(fit['widths'],fit['seeds']):
        p,idx=choose(policy,k,u,fit['count'])
        yes,same,_,_=joint(u+100000,fit['count'],k)
        def prefix(x,y):
            return update(model,k,x[:12,idx],y[:12,idx])
        prior=prefix(yes,same)
        future=same.copy()
        future[12:]=~future[12:]
        assert np.array_equal(prior,prefix(yes,future))
        assert np.array_equal(prior,prefix(yes[:12],same[:12]))
        assert np.array_equal(prior,update(model,k,yes[:12,idx[::-1]],same[:12,idx[::-1]])[::-1])
        body=dict(old=prior.tolist(),idx=idx)
        records[str(k)]=dict(body=body,checksum=fingerprint(body))
    save(dest,seed+'.json.gz',dict(policy=policy,model=model,records=records))
    print('Locked old relation state',seed,model)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
