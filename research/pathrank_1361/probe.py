"""Measure retained regions after every short answer has been checked."""
from pathlib import Path
import sys
from train import (read,save,np,archive,pool,matrix,tensors,local,infer,teacher,episodes,
                   search,readout,ARMS)


def run(dest,seed,cfg):
    params=np.asarray(archive('factorlearn_1358',seed+'.json.gz')['learned']['params'])
    data={}
    for size in cfg['sizes']:
        bank=pool(size)
        enc=tensors(bank,size)
        ref=matrix(bank,size)
        for i,p,ids,seq in episodes(size,cfg):
            history=[bank[j] for j in ids]
            ys=[teacher(p,q) for q in history]
            rows,base=local(history,ys,size)
            assert all(rows) and len(rows)==len(ids)
            learned,fixed=infer(enc[ids,ys][None],params,base)[2:4]
            results={}
            for m in ARMS:
                probs={'learned':learned,'fixed':fixed}.get(m,np.full(2*size,.5))
                steps=search(rows,cfg['width'],probs,m,cfg['order']+1000*size+i)
                count,v=readout(steps,seq)
                results[m]=dict(steps=steps,count=count,values=v)
            # The hidden rule and full solution set enter scoring only.
            keep=(ref[ids]==np.array(ys)[:,None]).all(0)
            truth=matrix(seq,size)
            assert keep[p]
            joint=np.rint(1e6*truth[:,keep].mean(1)).astype(int).tolist()
            for r in results.values():
                r['retained']=any(all(y<0 or (p>>j)&1==y for j,y in enumerate(v))
                                  for v in r['steps'][-1]['remaining'])
            data[f'{size}/{i}']=dict(ids=ids,ys=ys,truth=truth[:,p].tolist(),possible=int(keep.sum()),
                                    joint=joint,results=results)
    save(dest,seed+'.json.gz',data)
    print('Checked bounded paths',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,seed,path=sys.argv[1:]
    run(Path(dest),seed,read(Path(path)))