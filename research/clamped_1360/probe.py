"""Use matched feedback for all readouts and evaluate the old failures separately."""
from pathlib import Path
import sys
from train import (read,save,np,archive,pool,matrix,tensors,local,infer,fresh,teacher,
                   reuse,sticky,forecast,FIXED,sampling,SOURCES,PROBS)


def test(bank,enc,ref,bits,params,ids,ys,tests,p,size):
    _,base=local([bank[j] for j in ids],ys,size)
    assert base and all(base)
    probs=infer(enc[ids,ys][None],params,base)
    forecasts=np.array([reuse(q,probs) for q in tests]).T
    scores=dict(zip(PROBS,forecasts,strict=True))
    forced=[sticky([base],q) for q in tests]
    scores['force']=np.array([x if v is None else v for v,x in zip(forced,forecasts[0],strict=True)])
    # Only these reference measurements use the full table set and the hidden rule.
    truth=matrix(tests,size)
    keep=(ref[ids]==np.array(ys)[:,None]).all(0)
    assert keep[p]
    mass=np.where(bits[keep][None],probs[:,None],1-probs[:,None]).prod(2)
    assert (mass>0).all()
    scores['joint']=truth[:,keep].mean(1)
    values={k:np.rint(1e6*v).astype(int).tolist() for k,v in scores.items()}
    return dict(ids=ids,ys=ys,probs=probs.tolist(),forecasts=values,forced=forced,
                truth=truth[:,p].tolist(),possible=int(keep.sum()),support=mass.sum(1).tolist())


def run(dest,seed,cfg):
    weights=np.asarray(archive('factorlearn_1358',seed+'.json.gz')['learned']['params'])
    results={}
    for size in cfg['sizes']:
        bank=pool(size)
        enc=tensors(bank,size)
        ref=matrix(bank,size)
        bits=(np.arange(4**size)[:,None]>>np.arange(2*size))&1
        for i,(p,init,menus,tests) in enumerate(sampling(size,cfg)):
            for mode in SOURCES:
                ids=init.copy()
                ys=[teacher(p,bank[ids[0]])]
                for panel in menus:
                    if mode=='random':
                        j=0
                    else:
                        scores=forecast('fixed',FIXED,bank,enc,ids,ys,panel,size)
                        j=min(range(8),key=lambda k:abs(scores[k]-500000))
                    ids.append(panel[j])
                    ys.append(teacher(p,bank[panel[j]]))
                results[f'{size}/{mode}/{i}']=test(bank,enc,ref,bits,weights,ids,ys,tests,p,size)
        if size==5:
            old=archive('longread_1359',seed+'.json.gz')['5/random/79']
            p,seq=list(fresh(5,archive('longread_1359','fit.json')))[79]
            ix=[n-12 for n in cfg['regression']]
            r=test(bank,enc,ref,bits,weights,old['ids'],old['ys'],[seq[j] for j in ix],p,size)
            assert r['forecasts']['trained']==[old['forecasts']['trained'][j] for j in ix]
            results['regression']=r
    save(dest,seed+'.json.gz',results)
    print('Measured constraint placement',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,path=sys.argv[1:]
    run(Path(dest),seed,read(Path(path)))