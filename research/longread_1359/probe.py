"""Hold the teaching lists fixed. Limit exhaustive references to named controls."""
from pathlib import Path
import sys
from train import (SEEDS,read,save,np,archive,pool,matrix,tensors,local,infer,fresh,
                   reuse,redraw,SOURCES,ARMS)


def comparable(r,mode):
    if mode!='random':
        return r
    # The two neural models score the same random panel independently.
    reports=[dict(row,scores={k:v for k,v in row['scores'].items() if k!='trained'})
             for row in r['report']]
    return dict(r,report=reports)


def run(dest,seed,cfg):
    old=archive('factorlearn_1358',seed+'.json.gz')
    control=archive('factorlearn_1358',str(SEEDS[1-SEEDS.index(int(seed))])+'.json.gz')
    weights=np.asarray(old['learned']['params'])
    results={}
    for size in cfg['sizes']:
        bank=pool(size)
        enc=tensors(bank,size)
        ref=matrix(bank,size)
        allbits=(np.arange(4**size)[:,None]>>np.arange(2*size))&1
        for i,(p,tests) in enumerate(fresh(size,cfg)):
            truth=matrix(tests,size)
            for mode in SOURCES:
                record=old['records'][str(size)][i][mode]
                assert comparable(record,mode)==comparable(control['records'][str(size)][i][mode],mode)
                ids,ys=record['ids'],record['ys']
                h=enc[ids,ys][None]
                _,base=local([bank[j] for j in ids],ys,size)
                regular=infer(h,weights,base)
                keep=(ref[ids]==np.array(ys)[:,None]).all(0)
                assert keep[p]
                marginal=allbits[keep].mean(0)
                probs=np.vstack([regular,marginal])
                values={m:v for m,v in zip(ARMS[:5],np.array([reuse(q,probs) for q in tests]).T,strict=True)}
                values['redraw']=np.array([redraw(q,regular[0]) for q in tests])
                values['joint']=truth[:,keep].mean(1)
                values={k:np.rint(1e6*v).astype(int).tolist() for k,v in values.items()}
                results[f'{size}/{mode}/{i}']=dict(ids=ids,ys=ys,probs=probs.tolist(),forecasts=values,
                        truth=truth[:,p].tolist(),possible=int(keep.sum()))
    save(dest,seed+'.json.gz',results)
    print('Checked frozen readouts',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,path=sys.argv[1:]
    run(Path(dest),seed,read(Path(path)))