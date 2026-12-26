"""Train two shared read projections using the locked T1203b exclusion schedule."""
import argparse,json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from project import net,prior,load,read,schedule,lesson,run,zeros,fingerprint,stop,TRAINED,SEEDS


def digest(values):return [fingerprint(v) for v in values]


def resume(folder,meta,step):
    record=json.loads((folder/'train.json').read_bytes())
    assert record['end']==step and record['identity']==meta
    with np.load(folder/'shared.npz',allow_pickle=False) as arr:
        out=[{k:arr[tag+k] for k in ('m2','m4')} for tag in 'pmv']
    assert digest(out)==record['finish']
    assert all(a.shape==(64,128) and a.dtype==np.float32 and np.isfinite(a).all() for d in out for a in d.values())
    return out


def train(dest,base,gate,seed,arm,start,previous):
    begin=perf_counter_ns();p,w,meta=load(base,gate,seed,arm)
    assert bool(start)==bool(previous)
    proj,m,v=values=resume(previous,meta,start) if start else [zeros() for _ in range(3)]
    initial=digest(values);records=[];steps=schedule(seed)
    history=read(f'{seed}-{arm}-s{start+24}/train.json')['records']
    for i,(rows,ref) in enumerate(zip(steps[start:start+24],history,strict=True),start+1):
        stop();assert i==ref['step'] and ref['rows']==json.loads(json.dumps(rows))
        before=fingerprint(proj)
        r=run(p,w,arm,proj,lesson(rows),grad=True)
        grad=r['projection'];norm=net.adam(proj,grad,m,v,i,.001)
        def norms(x):return [float(np.linalg.norm(x[k])) for k in ('m2','m4')]
        assert all(np.isfinite(a).all() for a in proj.values())
        records.append(dict(step=i,rows=rows,state=fingerprint(r['state']),scores=r['scores'].tolist(),
            loss=r['loss'],detail=r['details'],norm=norm,grads=norms(grad),sizes=norms(proj),
            before=before,after=fingerprint(proj),alpha=r['alpha'].tolist()))
    assert fingerprint(p)==meta['shared'] and fingerprint({'w':w})==meta['gate']
    stop();dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/'shared.npz',**{tag+k:a for tag,d in zip('pmv',values) for k,a in d.items()})
    prior.dump(dest/'train.json',dict(identity=meta,start=start,end=start+24,begin=initial,finish=digest(values),records=records))
    prior.dump(dest/'time.json',dict(ns=perf_counter_ns()-begin));print('trained',seed,arm,start+24,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('dest','base','gate'):cli.add_argument(k,type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS);cli.add_argument('arm',choices=TRAINED)
    cli.add_argument('start',type=int,choices=(0,24,48,72));cli.add_argument('previous',type=Path,nargs='?')
    train(**vars(cli.parse_args()))
