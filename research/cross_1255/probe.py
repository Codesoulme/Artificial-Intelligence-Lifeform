"""T1255. Exchange question coordinates while keeping each receipt stream intact."""
from pathlib import Path
import sys, gzip, json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from successive_1250 import probe as a
from shift_1254 import probe as b
from successive_1250.probe import (Reader, guard, prior, cli, net, stamp, reset, np,
    fingerprint, rank, remove, inspect, SITES)


def run(dest,base,gate,seed,arm,trained,cue,mode):
    guard()
    assert mode in ('ab','ba') and arm=='cue'
    model=Reader(base,gate,seed,arm,trained)
    # First letter selects the history, second selects the coordinate layout.
    if mode=='ab':
        env=a
        items=[[x,26,34] for x in (19,17,18)]+[[16,y,35] for y in (24,27,25)]
        questions=[[16,26,34],[16,26,35]]+items+list(prior.OLD)
    else:
        env=b
        items=[[x,25,34] for x in (18,16,17)]+[[19,y,35] for y in (27,24,26)]
        questions=[[19,25,34],[19,25,35]]+items+list(prior.OLD)
    rules=env.curriculum(); rows=[]
    for start in (0,8,16):
        state=net.start(model.p,8); batch=[dict(initial=stamp(state,i),steps=[]) for i in range(8)]
        personal=sum(v.nbytes for v in state.values())//8
        try:
            for step in range(9):
                guard()
                if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence')):raise SystemExit('STOP')
                ids=range(start,start+8); index=[env.schedule(n,cue)[step] for n in ids]
                x=np.array([[items[k]] for k in index]); mark=fingerprint(state)
                blind,keys=model.read(x,state); pre=rank(blind)
                assert fingerprint(state)==mark
                labels=[env.feedback(n,k,step,rules[n],cue) for n,k in zip(ids,index)]
                y=np.array(labels)[:,None]+1; stats=[None]*8
                if step>=6:
                    stats=remove(model,x,state,keys)
                else:
                    fixed={k:v for k,v in state.items() if k not in {s+'U2' for s in SITES}}
                    other=fingerprint(fixed)
                    for s in SITES:state[s+'U2'].fill(0)
                    assert other==fingerprint(fixed)
                mid=[stamp(state,i) for i in range(8)]; mark=fingerprint(state)
                z=model.teach(x,y,state,True)
                assert mark==fingerprint(state)
                reset(state);state=z['state']
                assert fingerprint(state)!=mark
                reads=inspect(model,state,questions)
                for i,r in enumerate(batch):
                    r['steps'].append(dict(item=index[i],receipt=labels[i],pre=pre[i,0].tolist(),
                        native=z['scores'][i,0].tolist(),prepared=mid[i],projection=stats[i],end=stamp(state,i),read=reads[i]))
        finally:reset(state)
        rows.extend(batch)
    model.check();guard()
    doc=dict(seed=seed,first=cue,mode=mode,questions=questions,rows=rows,identity=model.meta,projection=model.projection,
             extra=model.extra,historyBytes=0,personalBytes=personal,keyGap=model.keygap,reverseGap=model.gap32)
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}-{mode}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,sort_keys=True).encode(),mtime=0))
    print('Verified 24 continuous nine-step episodes',seed,cue,mode,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('mode',choices=('ab','ba'));run(**vars(p.parse_args()))
