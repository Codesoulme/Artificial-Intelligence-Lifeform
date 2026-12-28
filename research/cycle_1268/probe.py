"""Constrain old and new responses for two environments in one fast state per individual."""
from pathlib import Path
import gzip
import json
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from response_1267.probe import (Reader,check as previous,prior,cli,net,stamp,reset,np,
                                 fingerprint,rank,remove,SITES,env,enforce,inspect_all)
from cycle_1268 import stream


def check():
    previous()
    if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence')):
        raise SystemExit('STOP')


def run(dest,base,gate,seed,arm,trained,cue):
    check()
    assert arm=='cue'
    rules=stream.rules(env.curriculum())
    model=Reader(base,gate,seed,arm,trained)
    layouts=[stream.layout(i) for i in range(2)]
    items=layouts[0][2:]+layouts[1][2:]
    questions=layouts[0][:2]+layouts[1][:2]+items+list(prior.OLD)
    assert len(set(map(tuple,questions)))==32
    state=net.start(model.p,8)
    batch=[dict(initial=stamp(state,i),steps=[]) for i in range(8)]
    personal=sum(v.nbytes for v in state.values())//8
    history=np.empty((8,12,3),dtype=np.int16)
    try:
        for step in range(20):
            check()
            index=[stream.position(j,cue,step) for j in range(8)]
            x=np.array([[items[k]] for k in index])
            mark=fingerprint(state)
            blind,keys=model.read(x,state)
            pre=rank(blind)
            assert fingerprint(state)==mark
            start={s+'F2':state[s+'F2'].copy() for s in SITES}
            labels=[stream.feedback(j,k,step,rules) for j,k in enumerate(index)]
            y=np.array(labels)[:,None]+1
            stats=[None]*8
            if step>=12:
                stats=remove(model,x,state,keys)
            else:
                history[:,step]=x[:,0]
                for s in SITES:
                    state[s+'U2'].fill(0)
            mid=[stamp(state,i) for i in range(8)]
            mark=fingerprint(state)
            z=model.teach(x,y,state,True)
            assert mark==fingerprint(state)
            protected=enforce(model,history[:,:min(step+1,12)],x,labels,start,z['state'])
            reset(start)
            reset(state)
            state=z['state']
            assert fingerprint(state)!=mark
            reads=inspect_all(model,state,questions)
            for i,r in enumerate(batch):
                r['steps'].append(dict(item=index[i],receipt=labels[i],pre=pre[i,0].tolist(),
                    native=z['scores'][i,0].tolist(),prepared=mid[i],projection=stats[i],
                    constraint=protected[i],end=stamp(state,i),read=reads[i]))
    finally:
        reset(state)
        history.fill(0)
    model.check()
    check()
    doc=dict(rules=rules,seed=seed,cue=cue,rows=batch,identity=model.meta,projection=model.projection,
             extra=model.extra,historyBytes=history.nbytes//8,personalBytes=personal,
             keyGap=model.keygap,questions=questions)
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,sort_keys=True).encode(),mtime=0))
    print('Verified eight restoration histories',seed,cue,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=cli()
    p.add_argument('cue',type=int,choices=(34,35))
    run(**vars(p.parse_args()))
