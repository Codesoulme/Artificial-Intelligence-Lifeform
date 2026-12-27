"""Interleave two T1263 environments in one fast state per individual."""
from pathlib import Path
import gzip
import json
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from fresh_1263.probe import (Reader,guard,prior,cli,net,stamp,reset,np,fingerprint,rank,
                              remove,SITES,read_history,constrain,env)


def check():
    guard()
    if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence')):
        raise SystemExit('STOP')


def inspect_all(model,state,questions):
    mark=fingerprint(state)
    x=np.tile(np.array(questions),(8,1,1))
    assert x.shape==(8,32,3)
    a,keys=model.read(x,state)
    scores=model.decode(model.precise_keys(x,keys),state)['whiten']
    rev=x[:,::-1].copy()
    b,keys=model.read(rev,state,4)
    reverse=model.decode(model.precise_keys(rev,keys),state)['whiten'][:,::-1]
    assert mark==fingerprint(state)
    gaps=[float(abs(u-v).max()) for u,v in ((scores,reverse),(rank(a),rank(b)[:,::-1]),
          (a['coverage'],b['coverage'][:,::-1]))]
    assert gaps[0]<=1e-6 and gaps[1]<1e-4 and gaps[2]<=1e-6
    assert np.array_equal(rank(a).argmax(-1),rank(b)[:,::-1].argmax(-1))
    assert np.array_equal(scores.sum(2).argmax(-1),reverse.sum(2).argmax(-1))
    assert np.array_equal(a['coverage'].sum(2)>1.98,b['coverage'][:,::-1].sum(2)>1.98)
    return [dict(state=stamp(state,i),score=scores[i].tolist(),rank=rank(a)[i].tolist(),
                 coverage=a['coverage'][i].tolist(),dimensions=a['dimensions'][i].tolist(),
                 gaps=gaps) for i in range(8)]


def run(dest,base,gate,seed,arm,trained,cue):
    check()
    assert arm=='cue'
    rules=env.curriculum()
    model=Reader(base,gate,seed,arm,trained)
    layouts=[env.layout(i) for i in range(2)]
    items=layouts[0][2:]+layouts[1][2:]
    questions=layouts[0][:2]+layouts[1][:2]+items+list(prior.OLD)
    assert len(set(map(tuple,questions)))==32
    state=net.start(model.p,8)
    batch=[dict(initial=stamp(state,i),steps=[]) for i in range(8)]
    personal=sum(v.nbytes for v in state.values())//8
    history=np.empty((8,12,3),dtype=np.int16)
    try:
        for step in range(18):
            check()
            local,side=divmod(step,2)
            ids=range(8*side,8*side+8)
            index=[env.schedule(n,cue)[local] for n in ids]
            x=np.array([[items[6*side+k]] for k in index])
            mark=fingerprint(state)
            blind,keys=model.read(x,state)
            pre=rank(blind)
            assert fingerprint(state)==mark
            diagnostic=[None]*8
            if step:
                known=history[:,:min(step,12)]
                before=read_history(model,known,state)
            labels=[env.feedback(n,k,local,rules[n],cue) for n,k in zip(ids,index)]
            y=np.array(labels)[:,None]+1
            stats=[None]*8
            if local>=6:
                stats=remove(model,x,state,keys)
            else:
                history[:,step]=x[:,0]
                for s in SITES:
                    state[s+'U2'].fill(0)
            mid=[stamp(state,i) for i in range(8)]
            mark=fingerprint(state)
            z=model.teach(x,y,state,True)
            assert mark==fingerprint(state)
            protected=[None]*8
            if step:
                after=z['state']
                trial=read_history(model,known,after)
                changes=before.sum(2).argmax(-1)!=trial.sum(2).argmax(-1)
                take=(changes & (known!=x).any(-1)).any(1)
                diagnostic=[dict(before=before[i].tolist(),candidate=trial[i].tolist(),
                                 trial=stamp(after,i)) for i in range(8)]
                protected=constrain(model,history[:,:min(step+1,12)],x,state,after,take)
            reset(state)
            state=z['state']
            assert fingerprint(state)!=mark
            reads=inspect_all(model,state,questions)
            for i,r in enumerate(batch):
                r['steps'].append(dict(item=6*side+index[i],receipt=labels[i],pre=pre[i,0].tolist(),
                    native=z['scores'][i,0].tolist(),prepared=mid[i],projection=stats[i],
                    diagnostic=diagnostic[i],protection=protected[i],end=stamp(state,i),read=reads[i]))
    finally:
        reset(state)
        history.fill(0)
    model.check()
    check()
    doc=dict(seed=seed,cue=cue,rows=batch,identity=model.meta,projection=model.projection,
             extra=model.extra,historyBytes=history.nbytes//8,personalBytes=personal,
             keyGap=model.keygap,questions=questions)
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,sort_keys=True).encode(),mtime=0))
    print('Verified eight interleaved histories',seed,cue,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=cli()
    p.add_argument('cue',type=int,choices=(34,35))
    run(**vars(p.parse_args()))
