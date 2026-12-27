"""T1262. Protect previously seen inputs from the second teaching step onward."""
from pathlib import Path
import sys, gzip, json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from successive_1250 import probe as a
from shift_1254 import probe as b
from successive_1250.probe import (Reader, guard, prior, cli, net, stamp, reset, np,
    fingerprint, rank, remove, inspect, SITES)



from scope import blind as inputs


def protect(model,history,x,base,after):
    # Only known inputs, the current question, and two consecutive live states.
    # No expected answers, remote records or held-out queries.
    mark=fingerprint(base);stats=[{} for _ in range(len(x))]
    mask=(history==x).all(-1);assert (mask.sum(1)==1).all()
    initial={k:fingerprint({k:v}) for k,v in after.items() if k not in {s+'F2' for s in SITES}}
    ref=model.forward(inputs(history),None)['keys'];keys=model.precise_keys(history,ref)
    for s in SITES:
        q=net.Tensor(keys[s].astype(float))
        h=net.gelu(q@model.p[s+'F1'].astype(float)).v.astype(float)
        rows=h@model.maps32[s];key=s+'F2'
        for i,w in enumerate(rows):
            before=base[key][i].astype(float);delta=after[key][i].astype(float)-before
            responses=w@delta;leak=responses.copy();leak[mask[i]]=0
            correction,_,rank6,sv=np.linalg.lstsq(w,leak,rcond=1e-10)
            assert rank6==history.shape[1] and np.isfinite(correction).all()
            after[key][i][...]=before+(delta-correction)
            actual=w@(after[key][i].astype(float)-before)
            target=responses[mask[i]];residual=actual[mask[i]]-target
            stay=float(np.linalg.norm(residual));spill=float(np.linalg.norm(actual[~mask[i]]))
            assert max(stay,spill)<=1e-6
            stats[i][s]=dict(rank=int(rank6),condition=float(sv[0]/sv[-1]),
                unprotected=float(np.linalg.norm(leak)),spill=spill,stay=stay,
                original=float(np.linalg.norm(delta)),shift=float(np.linalg.norm(correction)),
                retained=float(np.linalg.norm(target)),effective=float(np.linalg.norm(after[key][i].astype(float)-before)))
    assert mark==fingerprint(base) and all(fingerprint({k:after[k]})==v for k,v in initial.items())
    return stats


def read_history(model,history,state):
    marker=fingerprint(state)
    keys=model.precise_keys(history,model.forward(inputs(history),None)['keys'])
    scores=model.decode(keys,state)['whiten']
    assert fingerprint(state)==marker and np.isfinite(scores).all()
    return scores


def constrain(model,history,x,base,after,take):
    # Slice the batch so only triggered examples enter the least squares solve.
    ids=np.flatnonzero(take)
    stats=[None]*len(x)
    if len(ids):
        active={k:v[ids].copy() for k,v in after.items()}
        ref={k:v[ids].copy() for k,v in base.items()}
        try:
            info=protect(model,history[ids],x[ids],ref,active)
            for i,detail in zip(ids,info,strict=True):
                stats[i]=detail
            for s in SITES:
                after[s+'F2'][ids]=active[s+'F2']
        finally:
            reset(active,ref)
    return stats


def run(dest,base,gate,seed,arm,trained,cue,mode):
    guard()
    tag=mode
    assert seed==283000 and arm=='cue' and (tag,cue) in [('aa',34),('aa',35),('ba',35)]
    model=Reader(base,gate,seed,arm,trained)
    env=a if tag[0]=='a' else b
    items=[[x,25,34] for x in (18,16,17)]+[[19,y,35] for y in (27,24,26)]
    questions=[[19,25,34],[19,25,35]]+items+list(prior.OLD)
    rules=env.curriculum()
    rows=[]
    for start in [8 if tag=='aa' else 0]:
        state=net.start(model.p,8)
        batch=[dict(initial=stamp(state,i),steps=[]) for i in range(8)]
        personal=sum(v.nbytes for v in state.values())//8
        history=np.empty((8,6,3),dtype=np.int16)
        try:
            for step in range(9):
                guard()
                if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence')):
                    raise SystemExit('STOP')
                ids=range(start,start+8)
                index=[env.schedule(n,cue)[step] for n in ids]
                x=np.array([[items[k]] for k in index])
                mark=fingerprint(state)
                blind,keys=model.read(x,state)
                pre=rank(blind)
                assert fingerprint(state)==mark
                diagnostic=[None]*8
                if step:
                    known=history[:,:min(step,6)]
                    before=read_history(model,known,state)
                labels=[env.feedback(n,k,step,rules[n],cue) for n,k in zip(ids,index)]
                y=np.array(labels)[:,None]+1
                stats=[None]*8
                if step>=6:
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
                    protected=constrain(model,history[:,:min(step+1,6)],x,state,after,take)
                reset(state)
                state=z['state']
                assert fingerprint(state)!=mark
                reads=inspect(model,state,questions)
                for i,r in enumerate(batch):
                    r['steps'].append(dict(item=index[i],receipt=labels[i],pre=pre[i,0].tolist(),
                        native=z['scores'][i,0].tolist(),prepared=mid[i],projection=stats[i],
                        diagnostic=diagnostic[i],protection=protected[i],end=stamp(state,i),read=reads[i]))
        finally:
            reset(state)
            history.fill(0)
        rows.extend(batch)
    model.check()
    guard()
    doc=dict(start=start,seed=seed,first=cue,mode=mode,questions=questions,rows=rows,identity=model.meta,
             projection=model.projection,extra=model.extra,historyBytes=history.nbytes//8,
             personalBytes=personal,keyGap=model.keygap,reverseGap=model.gap32)
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}-{mode}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,sort_keys=True).encode(),mtime=0))
    print('Verified 8 continuous nine-step episodes',seed,cue,mode,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=cli()
    p.add_argument('cue',type=int,choices=(34,35))
    p.add_argument('mode',choices=('aa','ba'))
    run(**vars(p.parse_args()))
