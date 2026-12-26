"""Controlled batching experiment. Only shared offline checkpoints leave this process."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import numpy as np
from lessons import schedules, SEEDS, METHODS

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'episodes_1199'))
from teach import prior,net,OPTIONS,fast190,fingerprint,read_base,guard,hashes


def stop():
    guard()
    if any((folder/'STOP').exists() for folder in (HERE,HERE/'evidence')):
        raise SystemExit('STOP')


def sources():
    return dict(previous=hashes(),current={f:sha256((HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
                                          for f in ('PLAN.md','lessons.py','train.py','test_pairs.py')})


def forward(p,rows):
    tokens=np.array([[s,q] for s,q,y,z in rows])
    labels=np.array([[y+1,z+1] for s,q,y,z in rows])
    source=np.array([[1,0]]*3)
    writable=source.copy();writable[2]=0
    return net.forward(p,(tokens,source,labels,writable,1,OPTIONS),mode='exact',grad=True,tick=stop)


def old(p):
    scores=prior.graph(p,prior.OLD)[0].v
    return scores.tolist(),int((scores.argmax(-1)==prior.OLD_Y).sum())


def save(out,p,m,v,meta,start):
    meta.update(sources=sources(),finish=[fingerprint(x) for x in (p,m,v)])
    prior.dump(out/'train.json',meta)
    np.savez(out/'shared.npz',**{f'{name}.{k}':a for name,d in zip('pmv',(p,m,v)) for k,a in d.items()})
    prior.dump(out/'time.json',dict(ns=clock()-start))


def load(folder,seed,method,end):
    meta=json.loads((folder/'train.json').read_bytes())
    assert (meta['seed'],meta['method'],meta['end'])==(seed,method,end) and meta['sources']==sources()
    arrays=read_base(folder/'shared.npz')
    assert meta['finish']==[fingerprint(x) for x in arrays]
    return arrays,meta


def prepare(out,seed):
    start=clock();plans=schedules(seed)
    p,curve=prior.train(seed)
    scores,n=old(p);assert n>=15
    before=fingerprint(p)
    first=plans['paired'][0]
    def gradient(rows):
        g=forward(p,rows)['grad']
        return np.concatenate([g[k].ravel() for k in sorted(g)]).astype(np.float64)
    ref=gradient(first)
    length=np.linalg.norm(ref)
    swap=float(np.linalg.norm(gradient((first[1],first[0],first[2]))-ref)/length)
    different=float(np.linalg.norm(gradient(plans['mixed'][0])-ref)/length)
    assert np.isfinite([swap,different,length]).all() and length>0 and fingerprint(p)==before
    prior.dump(out/'check.json',dict(seed=seed,old=n,swap=swap,across=different,norm=float(length)))
    assert swap<=1e-4 and different>max(1e-4,10*swap)
    m,v=({k:np.zeros_like(a) for k,a in p.items()} for _ in range(2))
    save(out,p,m,v,dict(seed=seed,method='base',end=0,warm=curve,old=scores),start)
    print('gradient',seed,n,swap,different,flush=True)


def train(out,seed,method,start,previous):
    tick=clock()
    (p,m,v),meta=load(previous,seed,method if start else 'base',start)
    plan=schedules(seed)[method]
    records=[]
    for i in range(start,start+24):
        stop();rows=plan[i];result=forward(p,rows)
        norm=net.adam(p,result['grad'],m,v,i+1,.001)
        assert np.isfinite([norm,result['loss']]).all()
        records.append(dict(step=i+1,rows=rows,loss=result['loss'],grad=norm,detail=result['details'],
                            prediction=result['scores'][:,1].tolist()))
        del result
    scores,_=old(p)
    save(out,p,m,v,dict(seed=seed,method=method,begin=meta['finish'],start=start,end=start+24,
                       records=records,old=scores),tick)
    print(seed,method,start+24,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS)
    cli.add_argument('method',choices=('base',*METHODS))
    cli.add_argument('start',type=int,choices=(0,24,48,72),nargs='?',default=0)
    cli.add_argument('previous',type=Path,nargs='?')
    args=cli.parse_args();stop();fast190.enable();args.out.mkdir(parents=True,exist_ok=False)
    if args.method=='base':
        assert not args.start and args.previous is None
        prepare(args.out,args.seed)
    else:train(**vars(args))
