"""Train with differentiable write targets. The evaluation path remains native."""
import argparse,json,sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np
from control import HERE,EX,LINK,SEEDS,REF,verified
sys.path.insert(0,str(LINK))
import link
from link import fit
from fit import net,prior,fingerprint,fast190
from schedule import schedule
METHODS=('linked',)


def stop():
    link.stop()
    if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence')):raise SystemExit('STOP')


def sources():
    files=[HERE/name for name in ('PLAN.md','control.py','learn.py','measure.py')]+[LINK/'link.py']
    return dict(base=fit.sources(),current={p.name:sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in files})


def save(folder,arrays,record,start):
    record.update(sources=sources(),finish=[fingerprint(a) for a in arrays]);prior.dump(folder/'train.json',record)
    np.savez(folder/'shared.npz',**{name+'.'+k:x for name,group in zip('pmv',arrays) for k,x in group.items()})
    prior.dump(folder/'time.json',dict(ns=clock()-start))


def restore(folder,seed,mode,end):
    record=json.loads((folder/'train.json').read_bytes())
    assert (record['seed'],record['method'],record['end'],record['sources'])==(seed,mode,end,sources())
    arrays=fit.read_base(folder/'shared.npz');assert [fingerprint(v) for v in arrays]==record['finish']
    return arrays,record


def base(folder,seed):
    begin=clock();original=verified(REF,f'{seed}-base/train.json');assert original['sources']==fit.sources()
    p,curve=prior.train(seed);scores,n=fit.old(p);init=fingerprint(p)
    assert init==original['finish'][0] and n>=15 and scores==original['old'] and curve==original['warm']
    rows=schedule(seed)[0];a,u,o=rows;other=next(y for y in range(4) if y not in u[2:])
    def probe(result):
        g=result['grad'];keys=('m2.values','m4.values')
        return dict(scores=result['scores'].tolist(),state=fingerprint(result['state']),loss=result['loss'],
                    details=result['details'],grad=fingerprint(g),
                    nonvalue=fingerprint({k:v for k,v in g.items() if k not in keys}),
                    values=[fingerprint({k:g[k]}) for k in keys])
    native=probe(fit.forward(p,rows,'exclude'));candidate=probe(link.forward(p,rows,True))
    changed=probe(link.forward(p,(a,(*u[:3],other),o),True))
    assert all(native[k]==candidate[k] for k in ('scores','state','loss','details','nonvalue'))
    assert candidate==changed and fingerprint(p)==init
    prior.dump(folder/'check.json',dict(seed=seed,old=n,initial=init,first=rows,alternate=other,
               native=native,linked=candidate,changed=changed))
    m,v=({k:np.zeros_like(x) for k,x in p.items()} for _ in range(2))
    assert [init,fingerprint(m),fingerprint(v)]==original['finish']
    save(folder,(p,m,v),dict(seed=seed,method='base',end=0,warm=curve,old=scores),begin)
    print(seed,'base and isolation verified',flush=True)


def train(folder,seed,mode,start,previous):
    begin=clock();(p,m,v),last=restore(previous,seed,mode if start else 'base',start)
    steps=schedule(seed);records=[]
    for i in range(start,start+24):
        stop();rows=steps[i];r=link.forward(p,rows,True);norm=net.adam(p,r['grad'],m,v,i+1,.001)
        assert np.isfinite([norm,r['loss']]).all()
        records.append(dict(step=i+1,rows=rows,loss=r['loss'],grad=norm,detail=r['details'],prediction=r['scores'][:,1].tolist()))
        del r
    scores,_=fit.old(p);end=start+24
    record=dict(seed=seed,method=mode,start=start,end=end,begin=last['finish'],records=records,old=scores)
    past=verified(REF,f'{seed}-exclude-s{end}/train.json')
    assert json.loads(json.dumps([r['rows'] for r in records]))==[r['rows'] for r in past['records']]
    if not start:
        assert all(records[0][k]==past['records'][0][k] for k in ('loss','prediction','detail'))
    save(folder,(p,m,v),record,begin);print(seed,mode,end,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('folder',type=Path);cli.add_argument('seed',type=int,choices=SEEDS)
    cli.add_argument('mode',choices=('base',*METHODS));cli.add_argument('start',type=int,choices=(0,24,48,72),nargs='?',default=0)
    cli.add_argument('previous',type=Path,nargs='?');args=cli.parse_args();stop();fast190.enable();args.folder.mkdir(parents=True,exist_ok=False)
    if args.mode=='base':base(args.folder,args.seed)
    else:train(**vars(args))
