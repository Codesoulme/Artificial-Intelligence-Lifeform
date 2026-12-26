"""Train three offline conditions using the same original 96 triples per seed."""
import argparse,json,sys,math
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np
from pairs import plans,SEEDS,METHODS,EX,HERE
import fit,ranking
from fit import net,prior,fingerprint,fast190,OPTIONS


def stop():
    fit.stop()
    if any((d/'STOP').exists() for d in (HERE,HERE/'evidence',EX/'results',HERE.parent/'alignment_1206')):raise SystemExit('STOP')


def sources():
    return dict(base=fit.sources(),current={f:sha256((HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
                                          for f in ('PLAN.md','pairs.py','ranking.py','learn.py','measure.py')})


def archive(name):
    folder=EX/'results';rel=name+'/train.json';buf=(folder/rel).read_bytes().replace(b'\r\n',b'\n')
    assert sha256(buf).hexdigest()==json.loads((folder/'records.json').read_bytes())[rel]
    return json.loads(buf)


def forward(p,rows,mode):
    if mode!='rank':return fit.forward(p,rows,'exclude')
    x=np.array([[s,q] for s,q,y,z in rows]);labels=np.array([[y+1,(y if i==1 else z)+1] for i,(s,q,y,z) in enumerate(rows)])
    source=np.array([[1,0]]*3);write=source.copy();write[2]=0
    return ranking.ranked(net)(p,(x,source,labels,write,1,OPTIONS),mode='exact',grad=True,tick=stop)


def save(folder,arrays,record,start):
    record.update(sources=sources(),finish=[fingerprint(a) for a in arrays]);prior.dump(folder/'train.json',record)
    np.savez(folder/'shared.npz',**{name+'.'+k:x for name,group in zip('pmv',arrays) for k,x in group.items()})
    prior.dump(folder/'time.json',dict(ns=clock()-start))


def restore(folder,seed,mode,end):
    record=json.loads((folder/'train.json').read_bytes())
    assert (record['seed'],record['method'],record['end'],record['sources'])==(seed,mode,end,sources())
    arrays=fit.read_base(folder/'shared.npz');assert [fingerprint(v) for v in arrays]==record['finish']
    return arrays,record


def probe(p,rows,mode):
    result=forward(p,rows,mode);g=result['grad'];detail=result['details']
    facts=dict(scores=result['scores'].tolist(),state=fingerprint(result['state']),
               aux=[detail['source'],detail['reconstruct']])
    grad=np.concatenate([g[k].ravel() for k in sorted(g)]).astype(np.float64)
    return grad,facts,result['loss']


def base(folder,seed):
    begin=clock();lesson=plans(seed);errors=ranking.check(net);original=archive(f'{seed}-base')
    p,curve=prior.train(seed);scores,n=fit.old(p);init=fingerprint(p)
    assert init==original['finish'][0] and n>=15 and scores==original['old'] and curve==original['warm']
    first=lesson['ordinary'][0][0];trials=[]
    for y in range(4):
        stop();k=next(i for i,(a,b,c) in enumerate(lesson['ordinary']) if a[:2]==first[:2] and a[2]==y)
        a,u,o=lesson['paired'][k];assert a[:2]==first[:2]
        z=next(v for v in range(4) if v not in u[2:]);other=(a,(*u[:3],z),o)
        g0,f0,l0=probe(p,lesson['ordinary'][k],'ordinary')
        g1,f1,l1=probe(p,lesson['paired'][k],'paired');g2,f2,l2=probe(p,lesson['rank'][k],'rank')
        assert f1==f2 and l2>=l1
        for mode,expected,loss in [('paired',g1,l1),('rank',g2,l2)]:
            g,f,l=probe(p,other,mode);assert f==f1 and loss==l and np.array_equal(g,expected);del g
        norms=[float(np.linalg.norm(v)) for v in (g0,g1,g2,g0-g1,g1-g2)]
        assert all(math.isfinite(x) for x in norms) and min(norms[:3])>0
        trials.append(dict(receipt=y,step=k+1,norms=norms,losses=[l0,l1,l2],ordinary=f0,paired=f1,alternate=z))
        del g0,g1,g2
    pooled=[math.hypot(*(r['norms'][i] for r in trials)) for i in range(5)]
    diff=[pooled[3]/pooled[0],pooled[4]/pooled[1]];assert fingerprint(p)==init
    prior.dump(folder/'check.json',dict(seed=seed,old=n,first=first,derivatives=errors,trials=trials,relative=diff,initial=init))
    print(seed,'old',n,'derivative',max(errors),'gradient changes',diff,flush=True)
    assert min(diff)>1.e-4
    m,v=({k:np.zeros_like(x) for k,x in p.items()} for _ in range(2))
    save(folder,(p,m,v),dict(seed=seed,method='base',end=0,warm=curve,old=scores),begin)


def train(folder,seed,mode,start,previous):
    begin=clock();(p,m,v),last=restore(previous,seed,mode if start else 'base',start)
    steps=plans(seed)[mode];records=[]
    for i in range(start,start+24):
        stop();rows=steps[i];r=forward(p,rows,mode);norm=net.adam(p,r['grad'],m,v,i+1,.001)
        assert np.isfinite([norm,r['loss']]).all()
        records.append(dict(step=i+1,rows=rows,loss=r['loss'],grad=norm,detail=r['details'],prediction=r['scores'][:,1].tolist()))
        del r
    scores,_=fit.old(p);end=start+24
    record=dict(seed=seed,method=mode,start=start,end=end,begin=last['finish'],records=records,old=scores)
    if mode=='ordinary':
        past=archive(f'{seed}-exclude-s{end}')
        assert all(json.loads(json.dumps(record[k]))==past[k] for k in ('seed','start','end','begin','records','old'))
        assert [fingerprint(a) for a in (p,m,v)]==past['finish']
    save(folder,(p,m,v),record,begin);print(seed,mode,end,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('folder',type=Path);cli.add_argument('seed',type=int,choices=SEEDS)
    cli.add_argument('mode',choices=('base',*METHODS));cli.add_argument('start',type=int,choices=(0,24,48,72),nargs='?',default=0)
    cli.add_argument('previous',type=Path,nargs='?');args=cli.parse_args();stop();fast190.enable();args.folder.mkdir(parents=True,exist_ok=False)
    if args.mode=='base':base(args.folder,args.seed)
    else:train(**vars(args))
