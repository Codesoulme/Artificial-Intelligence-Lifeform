"""Balanced supervision experiment. Only shared offline checkpoints leave this process."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import numpy as np
from schedule import schedule, SEEDS, METHODS
from objective import adapted, gradient_check

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'episodes_1199'))
from teach import prior,net,OPTIONS,fast190,fingerprint,read_base,guard,hashes


def stop():
    guard()
    if any((folder/'STOP').exists() for folder in (HERE,HERE/'evidence')):
        raise SystemExit('STOP')


def sources():
    return dict(previous=hashes(),current={f:sha256((HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
                                          for f in ('PLAN.md','schedule.py','fit.py','objective.py','measure.py')})


def forward(p,rows,method):
    tokens=np.array([[s,q] for s,q,y,z in rows])
    labels=np.array([[y+1,(y if i==1 and method=='exclude' else z)+1]
                     for i,(s,q,y,z) in enumerate(rows)])
    source=np.array([[1,0]]*3)
    writable=source.copy();writable[2]=0
    run=net.forward if method=='full' else adapted(net)
    return run(p,(tokens,source,labels,writable,1,OPTIONS),mode='exact',grad=True,tick=stop)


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
    start=clock();first=schedule(seed)[0]
    errors=gradient_check(net)
    p,curve=prior.train(seed)
    scores,n=old(p);assert n>=15
    before=fingerprint(p)
    positive,neg,oldrow=first
    other=next(k for k in range(4) if k not in neg[2:])
    variant=(positive,(*neg[:3],other),oldrow)
    def probe(rows,method):
        result=forward(p,rows,method)
        g=result['grad']
        facts=dict(prediction=result['scores'].tolist(),state=fingerprint(result['state']),
                   aux={k:v for k,v in result['details'].items() if k!='task'})
        return np.concatenate([g[k].ravel() for k in sorted(g)]).astype(np.float64),facts,result['loss']
    ref,facts,loss=probe(first,'full')
    length=np.linalg.norm(ref);assert length>0
    changed,b,_=probe(variant,'full')
    shift=float(np.linalg.norm(ref-changed)/length);del changed
    exp,c,loss2=probe(first,'exclude')
    diff=float(np.linalg.norm(ref-exp)/length);del ref
    rep,d,loss3=probe(variant,'exclude')
    assert facts==b==c==d and loss2==loss3 and exp.tobytes()==rep.tobytes()
    assert fingerprint(p)==before and np.isfinite([length,shift,diff]).all() and min(shift,diff)>1e-4
    prior.dump(out/'check.json',dict(seed=seed,old=n,derivatives=errors,shift=shift,diff=diff,
               loss=[loss,loss2],same=True,first=first,other=other,**facts))
    m,v=({k:np.zeros_like(a) for k,a in p.items()} for _ in range(2))
    save(out,p,m,v,dict(seed=seed,method='base',end=0,warm=curve,old=scores),start)
    print('gradient',seed,n,max(errors),shift,diff,flush=True)


def train(out,seed,method,start,previous):
    tick=clock()
    (p,m,v),meta=load(previous,seed,method if start else 'base',start)
    plan=schedule(seed)
    records=[]
    for i in range(start,start+24):
        stop();rows=plan[i];result=forward(p,rows,method)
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
