"""T1257. Conditional constraints on independent, continuous updates."""
from pathlib import Path
import sys, gzip, json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from successive_1250 import probe as a
from shift_1254 import probe as b
from successive_1250.probe import (Reader, guard, prior, cli, net, stamp, reset, np,
    fingerprint, rank, remove, inspect, SITES)


from shield_1253.probe import protect
from scope import blind as inputs


def read_six(model,history,state):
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
    tag,policy=mode.split('-')
    assert arm=='cue' and ((tag in ('ab','ba') and policy=='always') or
          (tag in ('aa','ba') and policy=='when' and seed==283000))
    model=Reader(base,gate,seed,arm,trained)
    env=a if tag[0]=='a' else b
    if tag[1]=='b':
        items=[[x,26,34] for x in (19,17,18)]+[[16,y,35] for y in (24,27,25)]
        questions=[[16,26,34],[16,26,35]]+items+list(prior.OLD)
    else:
        items=[[x,25,34] for x in (18,16,17)]+[[19,y,35] for y in (27,24,26)]
        questions=[[19,25,34],[19,25,35]]+items+list(prior.OLD)
    rules=env.curriculum()
    rows=[]
    for start in (0,8,16):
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
                if step>=6 and policy=='when':
                    before=read_six(model,history,state)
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
                if step>=6:
                    after=z['state']
                    if policy=='when':
                        trial=read_six(model,history,after)
                        changes=before.sum(2).argmax(-1)!=trial.sum(2).argmax(-1)
                        take=(changes & (history!=x).any(-1)).any(1)
                        diagnostic=[dict(before=before[i].tolist(),candidate=trial[i].tolist(),
                                         trial=stamp(after,i)) for i in range(8)]
                    else:
                        take=np.ones(8,dtype=bool)
                    protected=constrain(model,history,x,state,after,take)
                reset(state)
                state=z['state']
                assert fingerprint(state)!=mark
                reads=inspect(model,state,questions) if step>=6 else [None]*8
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
    doc=dict(seed=seed,first=cue,mode=mode,questions=questions,rows=rows,identity=model.meta,
             projection=model.projection,extra=model.extra,historyBytes=history.nbytes//8,
             personalBytes=personal,keyGap=model.keygap,reverseGap=model.gap32)
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}-{mode}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,sort_keys=True).encode(),mtime=0))
    print('Verified 24 continuous nine-step episodes',seed,cue,mode,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=cli()
    p.add_argument('cue',type=int,choices=(34,35))
    p.add_argument('mode',choices=('aa-when','ba-when','ab-always','ba-always'))
    run(**vars(p.parse_args()))
