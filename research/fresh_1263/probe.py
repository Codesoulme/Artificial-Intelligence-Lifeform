"""T1263. Both arms start from the same frozen parameters in separate runs."""
from pathlib import Path
import gzip, json, sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from early_1262.probe import (Reader,guard,prior,cli,net,stamp,reset,np,fingerprint,rank,
                              remove,inspect,SITES,read_history,constrain)
from fresh_1263 import environment as env


def branch(base,gate,seed,arm,trained,cue,block,early,rules):
    guard()
    assert arm=='cue'
    model=Reader(base,gate,seed,arm,trained)
    questions=env.layout(block)+list(prior.OLD)
    items=questions[2:8]
    start=8*block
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
            if step>=6 or (early and step>0):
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
            if step>=6 or (early and step>0):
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
    model.check()
    guard()
    return dict(rows=batch,identity=model.meta,projection=model.projection,extra=model.extra,
                historyBytes=history.nbytes//8,personalBytes=personal,
                keyGap=model.keygap,reverseGap=model.gap32,questions=questions)


def run(dest,base,gate,seed,arm,trained,cue,block):
    rules=env.curriculum()
    branches={}
    for mode in ('late','early'):
        branches[mode]=branch(base,gate,seed,arm,trained,cue,block,mode=='early',rules)
    for key in ('identity','projection','extra','questions','historyBytes','personalBytes'):
        assert branches['late'][key]==branches['early'][key]
    doc=dict(seed=seed,cue=cue,block=block,rules=rules,branches=branches)
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}-b{block}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,sort_keys=True).encode(),mtime=0))
    print('Verified eight paired nine-step episodes',seed,cue,block,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=cli()
    p.add_argument('cue',type=int,choices=(34,35))
    p.add_argument('block',type=int,choices=(0,1,2))
    run(**vars(p.parse_args()))
