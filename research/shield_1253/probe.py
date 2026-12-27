"""T1253: retain the current F2 update response, zero it on other seen inputs."""
import sys, hashlib, gzip, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from successive_1250.probe import (Reader,guard,curriculum,prior,cli,net,stamp,reset,
    schedule,feedback,np,fingerprint,rank,remove,inspect,SITES)


from scope import blind


def protect(model,history,x,base,after):
    # Only six past inputs, the current question, and two consecutive live states.
    # No expected answers, remote records or held-out queries.
    mark=fingerprint(base);stats=[{} for _ in range(len(x))]
    mask=(history==x).all(-1);assert (mask.sum(1)==1).all()
    initial={k:fingerprint({k:v}) for k,v in after.items() if k not in {s+'F2' for s in SITES}}
    ref=model.forward(blind(history),None)['keys'];keys=model.precise_keys(history,ref)
    for s in SITES:
        q=net.Tensor(keys[s].astype(float))
        h=net.gelu(q@model.p[s+'F1'].astype(float)).v.astype(float)
        rows=h@model.maps32[s];key=s+'F2'
        for i,w in enumerate(rows):
            before=base[key][i].astype(float);delta=after[key][i].astype(float)-before
            responses=w@delta;leak=responses.copy();leak[mask[i]]=0
            correction,_,rank6,sv=np.linalg.lstsq(w,leak,rcond=1e-10)
            assert rank6==6 and np.isfinite(correction).all()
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


def run(dest,base,gate,seed,arm,trained,cue,mode):
    guard(); model=Reader(base,gate,seed,arm,trained)
    items=[[a,25,34] for a in (18,16,17)]+[[19,a,35] for a in (27,24,26)]
    questions=[[19,25,34],[19,25,35]]+items+list(prior.OLD)
    rules=curriculum(); rows=[]
    for start in (0,8,16):
        state=net.start(model.p,8); batch=[dict(initial=stamp(state,i),steps=[]) for i in range(8)]
        personal=sum(v.nbytes for v in state.values())//8
        history=np.empty((8,6,3),dtype=np.int16)
        try:
            for step in range(9):
                guard()
                if any((d/'STOP').exists() for d in (HERE,HERE/'results',HERE/'evidence')):raise SystemExit('STOP')
                ids=range(start,start+8); index=[schedule(n,cue)[step] for n in ids]
                x=np.array([[items[k]] for k in index]); mark=fingerprint(state)
                blind,keys=model.read(x,state); pre=rank(blind)
                assert fingerprint(state)==mark
                labels=[feedback(n,k,step,rules[n],cue) for n,k in zip(ids,index)]
                y=np.array(labels)[:,None]+1; stats=[None]*8
                if step<6:history[:,step]=x[:,0]
                if step>=6:
                    stats=remove(model,x,state,keys)
                elif mode=='clear':
                    fixed={k:v for k,v in state.items() if k not in {s+'U2' for s in SITES}}
                    other=fingerprint(fixed)
                    for s in SITES:state[s+'U2'].fill(0)
                    assert other==fingerprint(fixed)
                mid=[stamp(state,i) for i in range(8)]; mark=fingerprint(state)
                z=model.teach(x,y,state,True)
                assert mark==fingerprint(state)
                protected=protect(model,history,x,state,z['state']) if step>=6 else [None]*8
                reset(state);state=z['state']
                assert fingerprint(state)!=mark
                reads=inspect(model,state,questions) if step>=6 else [None]*8
                for i,r in enumerate(batch):
                    r['steps'].append(dict(item=index[i],receipt=labels[i],pre=pre[i,0].tolist(),
                        native=z['scores'][i,0].tolist(),prepared=mid[i],projection=stats[i],protection=protected[i],end=stamp(state,i),read=reads[i]))
        finally:reset(state);history.fill(0)
        rows.extend(batch)
    model.check();guard()
    doc=dict(seed=seed,first=cue,mode=mode,questions=questions,rows=rows,identity=model.meta,projection=model.projection,
             extra=model.extra,historyBytes=history.nbytes//8,personalBytes=personal,keyGap=model.keygap,reverseGap=model.gap32)
    src=HERE.parent/'successive_1250/results';name=f'{seed}-c{cue}-{mode}.json.gz'
    raw=(src/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==json.loads((src/'records.json').read_bytes())[name]
    ref=json.loads(gzip.decompress(raw))
    for k in ('identity','extra','projection','questions','personalBytes'):assert ref[k]==json.loads(json.dumps(doc[k])),k
    for r,a in zip(rows,ref['rows'],strict=True):
        assert r['initial']==a['initial']
        for j,(e,f) in enumerate(zip(r['steps'],a['steps'],strict=True)):
            assert e['item']==f['item'] and e['receipt']==f['receipt']
            if j<=6:assert all(e[k]==f[k] for k in ('pre','native','prepared','projection'))
            if j<6:assert e['end']==f['read']['state']
            else:assert e['end']==e['read']['state']
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}-{mode}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,sort_keys=True).encode(),mtime=0))
    print('Verified 24 continuous nine-step episodes',seed,cue,mode,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('mode',choices=('original','clear'));run(**vars(p.parse_args()))
