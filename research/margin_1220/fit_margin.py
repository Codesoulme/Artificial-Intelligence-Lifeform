"""Equal-budget continuation from the same frozen T1217 projection."""
from pathlib import Path
from time import perf_counter_ns as clock
import json
import numpy as np
from margin import prior,net,ctx,run,init,lesson,schedule,stop,ARMS,common,fingerprint


def resume(path,meta,arm,step):
    log=json.loads((path/'train.json').read_bytes())
    assert log['identity']==meta and log['arm']==arm and log['end']==step
    with np.load(path/'shared.npz',allow_pickle=False) as z:
        assert set(z.files)=={a+b for a in 'pmv' for b in ('m2','m4')}
        states=[{k:z[a+k] for k in ('m2','m4')} for a in 'pmv']
    assert all(v.dtype==np.float32 and v.shape==(64,128) and np.isfinite(v).all() for d in states for v in d.values())
    assert list(map(fingerprint,states))==log['finish']
    return states


def fit(dest,base,gate,seed,trained,arm,start,previous):
    begin=clock();p,w,u,meta=init(base,gate,seed,trained);assert bool(start)==bool(previous)
    zero=lambda:{k:np.zeros_like(v) for k,v in u.items()}
    proj,m,v=states=resume(previous,meta,arm,start) if start else [u,zero(),zero()]
    first=list(map(fingerprint,states));records=[]
    steps=schedule(seed);archive=ctx.archive(f'{seed}-cue-s{start+24}/train.json')
    for step,old in enumerate(archive['records'],start+1):
        stop();rows=steps[step-1]
        assert old['step']==step and json.loads(json.dumps(rows))==old['rows']
        before=fingerprint(proj)
        r=run(p,w,proj,lesson(rows),arm);grad=r['projection']
        size=net.adam(proj,grad,m,v,step,.001)
        assert all(np.isfinite(a).all() for d in states for a in d.values())
        records.append(dict(step=step,rows=rows,before=before,after=fingerprint(proj),
                            state=fingerprint(r['state']),keys=fingerprint(r['keys']),
                            scores=r['scores'].tolist(),detail=r['details'],loss=r['loss'],
                            grad=fingerprint(grad),norm=size))
    assert len(records)==24 and meta['shared']==fingerprint(p) and meta['gate']==fingerprint({'w':w})
    stop();dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/'shared.npz',**{a+k:z for a,d in zip('pmv',states,strict=True) for k,z in d.items()})
    prior.dump(dest/'train.json',dict(identity=meta,arm=arm,start=start,end=start+24,begin=first,
               finish=list(map(fingerprint,states)),records=records))
    prior.dump(dest/'time.json',dict(ns=clock()-begin));print('trained',seed,arm,start+24,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    parser=common();parser.add_argument('arm',choices=ARMS)
    parser.add_argument('start',type=int,choices=(0,24,48,72));parser.add_argument('previous',type=Path,nargs='?')
    fit(**vars(parser.parse_args()))
