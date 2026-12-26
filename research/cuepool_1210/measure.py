"""Single-receipt SPORA T evaluation. No target appears in the read inputs."""
import argparse
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np
from learn import archive,backbone,resume,match
from pool import SEEDS,ARMS,net,prior,fingerprint,run,blind,OPTIONS,stop


def write(p,w,arm,x,y,state):
    ones=np.ones(x.shape[:2],int)
    return run(p,w,arm,(x,ones,y[:,None]+1,ones,1,OPTIONS),state=state)


def part(p,w,arm,cue,first,history):
    events=[((16+i//4,24+i%4,cue),y) for i in (first,first+1) for y in range(4)]
    x=np.array([[q] for q,y in events]);queries=np.array([[q,(a^2,b,c),(a,b^2,c),*prior.OLD] for q,_ in events for a,b,c in [q]])
    state=net.start(p,8);initial=fingerprint(state);times=[];updated={}
    try:
        start=clock();before=run(p,w,arm,blind(x),state=state,mode='off');times.append(clock()-start)
        start=clock();frozen=run(p,w,arm,blind(queries),state=state,mode='off');times.append(clock()-start)
        assert initial==fingerprint(state)==fingerprint(frozen['state'])==fingerprint(before['state'])
        y=np.array([r for _,r in events]);start=clock();written=write(p,w,arm,x,y,state);times.append(clock()-start)
        updated=written['state'];mark=fingerprint(updated);assert mark!=initial==fingerprint(state)
        assert all(not np.shares_memory(v,state[k]) for k,v in updated.items())
        start=clock();after=run(p,w,arm,blind(queries),state=updated,mode='off');times.append(clock()-start)
        tokens,z,_,wr,n,opts=blind(queries)
        dummy=run(p,w,arm,(tokens,z,z+4,wr,n,opts),state=updated,mode='off')
        assert after['scores'].tobytes()==dummy['scores'].tobytes() and mark==fingerprint(updated)==fingerprint(after['state'])==fingerprint(dummy['state'])
        pick=(first//2+cue)%8;slice1=slice(pick,pick+1);zero=net.start(p,1)
        one=run(p,w,arm,blind(x[slice1]),state=zero,mode='off')
        single=write(p,w,arm,x[slice1],y[slice1],zero)['state']
        test=run(p,w,arm,blind(queries[slice1]),state=single,mode='off')
        errors=[match(one['scores'],before['scores'][slice1]),match(test['scores'],after['scores'][slice1]),
                match(before['scores'],frozen['scores'][:,:1])]
        rows=[]
        for j,(q,label) in enumerate(events):
            def sig(s):return fingerprint({k:v[j:j+1] for k,v in s.items()})
            old=history[q,label];assert old['initial']==sig(state) and old['queries']==queries[j].tolist()
            errors.extend((match(before['scores'][j,0],np.array(old['prediction'])),match(frozen['scores'][j],np.array(old['frozen']))))
            vectors={}
            for key in ('m2.','m4.'):
                address=written['keys'][key][j,0];other=after['keys'][key][j,:3]
                assert np.max(abs(address-other[0]))<=1e-5
                assert np.array_equal(address,before['keys'][key][j,0]) and np.array_equal(other,frozen['keys'][key][j,:3])
                assert np.max(abs(address-written['keys'][key][j-j%4,0]))<=1e-5
                vectors[key[1]]=dict(write=address.tolist(),read=other.tolist())
            alpha=float(before['alpha'][j,0]);assert abs(alpha-written['alpha'][j,0])<1e-6
            assert np.max(abs(after['alpha'][j,:3]-alpha))<1e-6
            rows.append(dict(question=q,receipt=label,queries=queries[j].tolist(),prediction=before['scores'][j,0].tolist(),
                frozen=frozen['scores'][j].tolist(),after=after['scores'][j].tolist(),initial=sig(state),updated=sig(updated),
                alpha=alpha,vectors=vectors))
        return dict(start=first,rows=rows,checked=pick,diff=max(errors),storage=sum(v.nbytes for v in updated.values())//8),times
    finally:
        for group in (state,updated):
            for a in group.values():a.fill(0)


def piece(dest,checkpoint,trained,seed,arm,cue,first):
    p,shared=backbone(checkpoint,seed);mode='constant' if arm=='constant' else 'cue'
    w,_,_=resume(trained,seed,mode,96,shared)
    if arm=='half':w.fill(0)
    w.flags.writeable=False;gate=fingerprint({'w':w})
    doc=archive(f'{seed}-exclude-c{cue}/trace.json.gz');assert doc['shared']==shared
    history={(tuple(r['question']),r['receipt']):r for b in doc['batches'] for r in b['rows']};assert len(history)==64
    batches=[];times=[]
    for start in (first,first+2):
        stop();r,t=part(p,w,arm,cue,start,history);batches.append(r);times.append(t)
    assert fingerprint(p)==shared and gate==fingerprint({'w':w});stop();dest.mkdir(parents=True,exist_ok=False)
    prior.dump(dest/'trace.json.gz',dict(seed=seed,method=arm,shared=shared,cue=cue,gate=gate,batches=batches))
    prior.dump(dest/'time.json',times);print(seed,arm,cue,first,'OK',flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('dest','checkpoint','trained'):cli.add_argument(k,type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS);cli.add_argument('arm',choices=ARMS)
    cli.add_argument('cue',type=int,choices=(34,35));cli.add_argument('first',type=int,choices=(0,4,8,12))
    piece(**vars(cli.parse_args()))
