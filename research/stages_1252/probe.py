"""T1252: re-create both histories, fork only at a revision and discard the fork."""
import sys, hashlib, gzip, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from successive_1250.probe import (Reader,guard,curriculum,prior,cli,net,stamp,reset,
    schedule,feedback,np,fingerprint,rank,remove,inspect,SITES)


def interim(model,state,questions):
    mark=fingerprint(state)
    x=np.tile(np.array(questions),(8,1,1))
    a,_=model.read(x,state)
    assert fingerprint(state)==mark
    out=[dict(state=stamp(state,i),score=model.last['whiten'][i].tolist(),rank=rank(a)[i].tolist(),
         **{k:a[k][i].tolist() for k in ('scope','fraction','coverage','value','before')}) for i in range(8)]
    model.last=None
    return out


def run(dest,base,gate,seed,arm,trained,cue,mode):
    guard(); model=Reader(base,gate,seed,arm,trained)
    items=[[a,25,34] for a in (18,16,17)]+[[19,a,35] for a in (27,24,26)]
    questions=[[19,25,34],[19,25,35]]+items+list(prior.OLD)
    rules=curriculum(); rows=[]
    for start in (0,8,16):
        state=net.start(model.p,8); batch=[dict(initial=stamp(state,i),steps=[]) for i in range(8)]
        personal=sum(v.nbytes for v in state.values())//8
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
                if step>=6:
                    trial=model.teach(x,y,state,True)
                    try:
                        assert fingerprint(state)==mark and fingerprint(trial['state'])!=mark
                        direct=interim(model,trial['state'],questions)
                    finally:reset(trial['state'])
                    assert fingerprint(state)==mark
                    stats=remove(model,x,state,keys)
                    removed=interim(model,state,questions)
                elif mode=='clear':
                    fixed={k:v for k,v in state.items() if k not in {s+'U2' for s in SITES}}
                    other=fingerprint(fixed)
                    for s in SITES:state[s+'U2'].fill(0)
                    assert other==fingerprint(fixed)
                mid=[stamp(state,i) for i in range(8)]; mark=fingerprint(state)
                z=model.teach(x,y,state,True)
                assert mark==fingerprint(state)
                reset(state);state=z['state']
                assert fingerprint(state)!=mark
                reads=inspect(model,state,questions) if step>=6 else None
                for i,r in enumerate(batch):
                    event=dict(item=index[i],receipt=labels[i],pre=pre[i,0].tolist(),native=z['scores'][i,0].tolist(),
                        prepared=mid[i],projection=stats[i],end=stamp(state,i))
                    if reads is not None:
                        event.update(removed=removed[i],direct=direct[i],read=reads[i])
                    r['steps'].append(event)
        finally:reset(state)
        rows.extend(batch)
    model.check();guard()
    doc=dict(seed=seed,first=cue,mode=mode,questions=questions,rows=rows,identity=model.meta,projection=model.projection,
             extra=model.extra,personalBytes=personal,keyGap=model.keygap,reverseGap=model.gap32)
    # Only now load the reference. No archived answer is used by any update.
    src=HERE.parent/'successive_1250/results';name=f'{seed}-c{cue}-{mode}.json.gz'
    raw=(src/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==json.loads((src/'records.json').read_bytes())[name]
    ref=json.loads(gzip.decompress(raw))
    for k in ('identity','extra','projection','questions','personalBytes'):assert ref[k]==json.loads(json.dumps(doc[k])),k
    for r,a in zip(rows,ref['rows'],strict=True):
        assert r['initial']==a['initial']
        for j,(e,f) in enumerate(zip(r['steps'],a['steps'],strict=True)):
            assert all(e[k]==f[k] for k in ('item','receipt','pre','native','prepared','projection'))
            assert e['end']==f['read']['state']
            if j>=6:
                assert e['read']==f['read'] and e['removed']['state']==e['prepared']
                assert e['direct']['state'] not in (e['prepared'],e['end'],r['steps'][j-1]['end'])
                del e['read']
    dest.mkdir(exist_ok=True)
    with (dest/f'{seed}-c{cue}-{mode}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(doc,sort_keys=True).encode(),mtime=0))
    print('Reproduced 216 writes with 72 single-step controls',seed,cue,mode,flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    p=cli();p.add_argument('cue',type=int,choices=(34,35));p.add_argument('mode',choices=('original','clear'));run(**vars(p.parse_args()))
