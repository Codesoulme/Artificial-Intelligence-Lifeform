"""Write per-source prefixes, then exercise local replay and isolation."""
from pathlib import Path
import sys
from train import (read,save,fit,choose,history,advance,fingerprint,np,PairMemory)


def run(dest,seed,cfg):
    model=fit(int(seed))
    records={}
    for k,u in zip(cfg['widths'],cfg['seeds']):
        _,idx=choose(model['policy'],k,u,cfg['count'])
        a,b=history(u+100000,cfg['count'],k)[:2]
        args=(model['z'],k,len(idx),model['weights'])
        yes,same=a[:24,idx],b[:24,idx]
        mem=advance(PairMemory(*args),yes,same,True)
        clean=advance(PairMemory(*args),yes,same)
        assert np.array_equal(mem.state,clean.state)
        positions=np.arange(len(idx))
        keep=positions%7!=0
        changed=positions[~keep]
        mem.observe(changed,a[24,idx][~keep],b[24,idx][~keep])
        assert np.array_equal(mem.state[keep],clean.state[keep])
        assert not np.array_equal(mem.state[~keep],clean.state[~keep])
        mem.restore(changed,clean.state[~keep].tolist())
        assert np.array_equal(mem.state,clean.state)
        one=advance(PairMemory(model['z'],k,1,model['weights']),yes[:,0:1],same[:,0:1])
        mem.restore([0],one.state)
        assert np.array_equal(mem.state,clean.state)
        body=dict(prefix=mem.state.tolist(),idx=idx)
        records[str(k)]=dict(body=body,checksum=fingerprint(body))
    save(dest,seed+'.json.gz',dict(model=model,records=records))
    print('Learned transition distribution',seed,model['weights'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,config_path=sys.argv[1:]
    run(Path(dest),seed,read(Path(config_path)))
