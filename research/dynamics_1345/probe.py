"""Checkpoint each branch before the second half of the shared history."""
from pathlib import Path
import sys
from train import (read,save,model,choose,streams,track,fingerprint,np)


def run(dest,seed,fit):
    policy,z,learning=model(int(seed))
    rate=learning['hazard']
    records={}
    for k,u in zip(fit['widths'],fit['seeds']):
        _,idx=choose(policy,k,u,fit['count'])
        data,_,_=streams(u,fit['count'],k)
        prefix={}
        for m,(a,b) in data.items():
            yes,same=a[:,idx],b[:,idx]
            h=track(z,k,yes[:12],same[:12],rate)
            flipped=same.copy()
            flipped[12:]=~flipped[12:]
            assert np.array_equal(h,track(z,k,yes[:12],flipped[:12],rate))
            assert np.array_equal(h,track(z,k,yes[:12,::-1],same[:12,::-1],rate)[::-1])
            assert np.array_equal(b[-6:],data['steady'][1][-6:])
            prefix[m]=h.tolist()
        body=dict(prefix=prefix,idx=idx)
        records[str(k)]=dict(body=body,checksum=fingerprint(body))
    save(dest,seed+'.json.gz',dict(model=z,policy=policy,learning=learning,records=records))
    print('Learned switching rate',seed,learning)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
