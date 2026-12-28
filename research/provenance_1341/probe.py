"""Checkpoint before reports and check deletion and label recoding."""
from pathlib import Path
import sys
from train import (read,save,learn,tasks,advance,np,fingerprint,estimate,
                   reliability,run_case,act,visible)


def run(dest,seed,fit):
    theta=learn(int(seed))
    history,y,cases=tasks(fit)
    _,state=advance(history,theta)
    p=reliability(theta,state)
    records={}
    for case,(x,echo,sample) in cases.items():
        r=estimate(theta,sample)
        rec={}
        for after in (False,True):
            vals=run_case(x,p,'estimated',after,r)
            twin=run_case(5-x,p,'estimated',after,r)
            assert np.array_equal(twin[:,0],np.where(vals[:,0]<0,-1,5-vals[:,0]))
            assert np.array_equal(twin[:,1:],vals[:,1:])
            if after:
                for m in ('estimated','origin'):
                    mask=visible(x,True,m,r,echo if m=='origin' else None)
                    assert np.array_equal(act(x,p,mask),act(np.where(mask,x,(x+1)%6),p,mask))
            rec[str(int(after))]=fingerprint(dict(items=vals.tolist()))
        records[case]=dict(rate=r,checks=rec)
    save(dest,seed+'.json.gz',dict(theta=theta,state=state,checksum=fingerprint(state),records=records))
    print('Checked replay, redaction and code swap',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
