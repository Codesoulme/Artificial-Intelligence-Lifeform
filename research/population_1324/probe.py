"""Process each observation once and checkpoint one lane at the mid-point."""
from pathlib import Path
import sys
from train import read,save,np,estimate,samples,material,Memory,decide,NAMES


def run(dest,seed,fit):
    params=estimate(samples(int(seed)))
    records={}
    for case,order,a,b,_ in material(fit):
        bank=Memory(params,a.shape[-1])
        alias=Memory(params,a.shape[-1])
        assert np.all(bank.read('unseen')==.5) and not bank.bank
        out=[]
        for j,(k,i) in enumerate(order):
            key=str(k)
            prior={n:v.tobytes() for n,v in bank.bank.items() if n!=key}
            val=bank.write(key,a[i,k],b[i,k])
            assert prior=={n:v.tobytes() for n,v in bank.bank.items() if n!=key}
            renamed=alias.write(str((3*k+5)%8),a[i,k],b[i,k])
            assert np.array_equal(val,renamed)
            assert np.array_equal(bank.read(key),val)
            out.append(val)
            if j==57:
                snap=bank.snapshot()
                for n in bank.bank:
                    bank.read(n)
                assert bank.snapshot()==snap
        probs=dict(zip(NAMES,np.stack(out,axis=1)))
        records[case]=dict(snapshot=snap,suffix=[v[:,0].tolist() for v in out[58:]],
            p={m:np.rint(x*1e6).astype(int).tolist() for m,x in probs.items()},
            acts={m:decide(x).tolist() for m,x in probs.items()})
    save(dest,seed+'.json.gz',dict(params=params,records=records))
    print('Verified local writes and saved single-lane states',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,fit=sys.argv[1:]
    run(Path(dest),seed,read(Path(fit)))
