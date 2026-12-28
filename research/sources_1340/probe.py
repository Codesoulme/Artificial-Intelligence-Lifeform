"""Save a shared prefix and verify source deletion and recoding."""
from pathlib import Path
import sys
from train import read,save,learn,tasks,advance,answer,np,fingerprint


def run(dest,seed,fit):
    theta=learn(int(seed))
    cases=dict(tasks(fit))
    prefix=cases['steady']['obs'][:12]
    _,state=advance(prefix,theta)
    records={}
    for case,d in cases.items():
        assert np.array_equal(d['obs'][:12],prefix)
        q,end=advance(d['obs'],theta)
        z,restored=advance(d['obs'][12:],theta,state)
        assert end==restored and np.array_equal(q['local'][12:],z['local'])
        p=np.take_along_axis(q['local'],d['source'],axis=2)
        x=d['values']
        a=answer(x,p)
        twin=answer(np.where(x<0,-1,5-x),p)
        assert np.array_equal(np.where(a[...,0]<0,-1,5-a[...,0]),twin[...,0])
        assert np.array_equal(a[...,1],twin[...,1])
        records[case]=dict(actions=a.tolist(),end=fingerprint(end))
    old=cases['change']['obs'].copy()
    old[cases['remove']['obs']==-1]=-1
    assert fingerprint(advance(old,theta)[1])==records['remove']['end']
    save(dest,seed+'.json.gz',dict(theta=theta,state=state,checksum=fingerprint(state),records=records))
    print('Checked local replay',seed,theta)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
