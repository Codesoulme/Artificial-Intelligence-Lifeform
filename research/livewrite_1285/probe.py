"""Live, isolated SPORA fast-weight writes. The task supplies authorization and the new value."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from livewrite_1285.train import ROOT,ARMS,read,save,gold
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint,remove,SITES,enforce
from cycle_1268.stream import layout


def inspect(model,state,questions):
    mark=fingerprint(state)
    x=np.tile(np.array(questions),(len(ARMS),1,1))
    def measure(queries,fake):
        r,keys=model.read(queries,state,fake)
        scores=model.decode(model.precise_keys(queries,keys),state)['whiten']
        return scores,r['coverage']
    score,c=measure(x,1)
    back,d=measure(x[:,::-1].copy(),4)
    assert fingerprint(state)==mark
    assert np.isfinite(score).all() and np.isfinite(c).all()
    return [dict(score=s.tolist(),coverage=v.tolist(),reverse=r[::-1].sum(1).argmax(1).tolist(),
                 scoreGap=float(abs(s-r[::-1]).max()),coverGap=float(abs(v-w[::-1]).max()))
            for s,v,r,w in zip(score,c,back,d)]


def write(model,state,items,destinations,value,count,init):
    ids=np.array([i for i,k in enumerate(destinations) if k is not None])
    evidence=[None]*len(ARMS)
    if not len(ids):
        return evidence
    sub={k:v[ids].copy() for k,v in state.items()}
    x=np.array([[items[destinations[i]]] for i in ids])
    memory=np.tile(np.array(items[:count]),(len(ids),1,1))
    start={s+'F2':sub[s+'F2'].copy() for s in SITES}
    if init:
        for s in SITES:
            sub[s+'U2'].fill(0)
    else:
        _,keys=model.read(x,sub)
        remove(model,x,sub,keys)
    mark=fingerprint(sub)
    z=model.teach(x,np.full((len(ids),1),value+1,dtype=int),sub,True)
    assert fingerprint(sub)==mark
    updated=z['state']
    constraints=enforce(model,memory,x,[value]*len(ids),start,updated)
    for k in state:
        state[k][ids]=updated[k]
    for i,c in zip(ids,constraints):
        evidence[i]=c
    reset(start)
    reset(sub)
    reset(updated)
    return evidence


def run(dest,base,gate,seed,trained,fit):
    check()
    model=Reader(base,gate,seed,'cue',trained)
    items=[layout(0)[2],layout(1)[6],layout(0)[7],layout(1)[2]]
    assert len({tuple(x) for x in items})==4
    state=net.start(model.p,len(ARMS))
    initial=fingerprint(model.p)
    memory=sum(v.nbytes for v in state.values())//len(ARMS)
    steps=[]
    try:
        for i in range(16):
            check()
            if i<4:
                value=(i+int(seed==283000))%4
                choices=[i]*len(ARMS)
            else:
                event=fit[str(seed)][i-4]
                value=event['value']
                routes=[gold()[i-4] if a=='oracle' else event['choices'][a] for a in ARMS]
                choices=[x if x<2 else None for x in routes]
            snapshot={k:v.copy() for k,v in state.items()}
            before=[stamp(state,j) for j in range(len(ARMS))]
            stats=write(model,state,items,choices,value,min(i+1,4),i<4)
            after=[stamp(state,j) for j in range(len(ARMS))]
            for j,k in enumerate(choices):
                if k is None:
                    assert before[j]==after[j] and stats[j] is None
                    assert all(np.array_equal(v[j],snapshot[p][j]) for p,v in state.items())
            reset(snapshot)
            readings=inspect(model,state,items)
            steps.append(dict(value=value,destinations=choices,before=before,after=after,stats=stats,reads=readings))
        model.check()
        assert fingerprint(model.p)==initial
    finally:
        reset(state)
    assert all(not v.any() for v in state.values())
    save(dest,str(seed)+'.json.gz',dict(seed=seed,arms=list(ARMS),items=items,steps=steps,bytes=memory,
                                       weights=initial,projection=model.projection,extra=model.extra))
    print('Checked live fast states and discarded private arrays.',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,base,gate,seed,trained,fit=sys.argv[1:]
    run(Path(dest),Path(base),Path(gate),int(seed),Path(trained),read(Path(fit)))
