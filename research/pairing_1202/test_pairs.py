"""Each row sees exactly one support and one receipt, followed only by read-only tests."""
import argparse
from pathlib import Path
from time import perf_counter_ns as clock
import numpy as np
from lessons import SEEDS,METHODS,words,move
from train import stop,prior,net,OPTIONS,load,fingerprint


def read(p,tokens,state,dummy):
    zeros=np.zeros(tokens.shape[:2],int)
    batch=(tokens,zeros,zeros+dummy,zeros,0,OPTIONS)
    return net.forward(p,batch,state=state,mode='off',tick=stop)['scores']


def write(p,support,receipts,state):
    ones=np.ones((len(support),1),int)
    batch=(support,ones,receipts[:,None]+1,ones,1,OPTIONS)
    return net.forward(p,batch,state=state,mode='exact',tick=stop)['state']


def part(p,cue,first):
    events=[(words(i,cue),y) for i in range(first,first+2) for y in range(4)]
    supports=np.array([[q] for q,y in events])
    queries=np.array([[q,move(q,0,2),move(q,1,2),*prior.OLD] for q,y in events])
    state=net.start(p,len(events));initial=fingerprint(state)
    times=[]
    try:
        t=clock();before=read(p,supports,state,1);times.append(clock()-t)
        t=clock();frozen=read(p,queries,state,1);times.append(clock()-t)
        assert fingerprint(state)==initial
        assert np.max(np.abs(frozen[:,0]-before[:,0]))<=1e-4
        assert np.array_equal(frozen[:,0].argmax(1),before[:,0].argmax(1))
        labels=np.array([y for q,y in events],int)
        t=clock();updated=write(p,supports,labels,state);times.append(clock()-t)
        try:
            assert fingerprint(state)==initial
            marker=fingerprint(updated)
            t=clock();after=read(p,queries,updated,1);times.append(clock()-t)
            assert read(p,queries,updated,4).tobytes()==after.tobytes()
            assert marker==fingerprint(updated)
            assert np.isfinite(after).all() and np.isfinite(frozen).all()
            # Recompute one entire branch without its seven neighbours.
            pick=(first//2+cue)%len(events)
            q,y=events[pick]
            single=prior.Network('fast',p)
            try:
                independent=single.predict(list(q))
                single.receive(y)
                scores=np.array(single.read(queries[pick].tolist()))
                diff=max(float(np.max(np.abs(scores-after[pick]))),float(np.max(np.abs(independent-before[pick,0]))))
                assert diff<=1e-4 and np.array_equal(scores.argmax(1),after[pick].argmax(1))
                assert np.argmax(independent)==before[pick,0].argmax()
            finally:single.close()
            rows=[]
            for i,(q,y) in enumerate(events):
                def digest(x):return fingerprint({k:v[i:i+1] for k,v in x.items()})
                rows.append(dict(question=q,receipt=y,queries=queries[i].tolist(),prediction=before[i,0].tolist(),
                                 frozen=frozen[i].tolist(),after=after[i].tolist(),initial=digest(state),updated=digest(updated)))
            return dict(start=first,rows=rows,checked=pick,diff=diff,storage=sum(v.nbytes for v in updated.values())//len(events)),times
        finally:
            for v in updated.values():v.fill(0)
    finally:
        for v in state.values():v.fill(0)


def evaluate(out,folder,seed,method,cue):
    stop();(p,m,v),meta=load(folder,seed,method,96);del m,v
    for a in p.values():a.flags.writeable=False
    data=[];times=[]
    for first in range(0,16,2):
        stop();batch,elapsed=part(p,cue,first)
        data.append(batch);times.append(elapsed)
    assert fingerprint(p)==meta['finish'][0]
    out.mkdir(parents=True,exist_ok=False)
    prior.dump(out/'trace.json.gz',dict(seed=seed,method=method,cue=cue,shared=meta['finish'][0],batches=data))
    prior.dump(out/'time.json',times)
    print(seed,method,cue,'64 single-feedback worlds',flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('folder',type=Path)
    cli.add_argument('seed',type=int,choices=SEEDS)
    cli.add_argument('method',choices=METHODS)
    cli.add_argument('cue',type=int,choices=(34,35))
    evaluate(**vars(cli.parse_args()))
