"""Revoke A after B without using the counterfactual trajectory."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from keepedit_1366.train import read,save,ARMS
from livewrite_1285.probe import inspect,write,ARMS as BATCH
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint
from cycle_1268.stream import layout


def run(dest,base,gate,seed,trained,fit):
    check()
    model=Reader(base,gate,seed,'cue',trained)
    cfg=fit[str(seed)]
    turn=int(seed==283000)
    items=layout(turn)[::1-2*turn]
    assert len(BATCH)==len(set(map(tuple,items)))==len(items)==8
    state=net.start(model.p,8)
    initial=fingerprint(model.p)
    memory=sum(v.nbytes for v in state.values())//8
    control={}
    def marks(z):
        return [stamp(z,j) for j in range(8)]
    def apply(z,choices,values,n,init):
        check()
        before=marks(z)
        stats=[None]*8
        for value in sorted(set(values)):
            active=[k if v==value else None for k,v in zip(choices,values)]
            evidence=write(model,z,items,active,value,n,init)
            for j,k in enumerate(active):
                if k is not None:
                    stats[j]=evidence[j]
        return dict(values=values,destinations=choices,before=before,after=marks(z),stats=stats,
                    reads=inspect(model,z,items))
    def hashes(z):
        return {k:fingerprint({k:v}) for k,v in z.items()}

    def copy(z):
        return {k:v.copy() for k,v in z.items()}
    def teach(z):
        return [apply(z,[i]*8,[p['first'][i] for p in cfg],i+1,True) for i in range(6)]
    def edit(z,index,undo=False):
        pos=[p['pos'][index] for p in cfg]
        values=[p['first'][k] if undo else p['new'][index] for p,k in zip(cfg,pos)]
        return apply(z,pos,values,6,False)
    def follow(z):
        steps=[apply(z,[6+i]*8,[p['extra'][i] for p in cfg],7+i,True) for i in range(2)]
        steps.append(apply(z,[p['pos'][2] for p in cfg],[p['new'][2] for p in cfg],8,False))
        return steps
    def observe(z):
        return dict(reads=inspect(model,z,items),after=marks(z))
    keys=['m2.F2','m4.F2']
    delta={}
    base={}
    try:
        first=teach(state)
        base=copy(state)
        a=edit(state,0)
        for k in keys:
            delta[k]=(state[k].astype(float)-base[k].astype(float)).astype(state[k].dtype)
        b=edit(state,1)
        sources=dict(first=hashes(base),both=hashes(state),delta=hashes(delta))
        trials={}
        for arm in ARMS:
            check()
            z=copy(base if arm=='full' else state)
            try:
                if arm in ('restore','replay'):
                    for k in keys:
                        z[k][...]=base[k]
                if arm=='subtract':
                    for k in keys:
                        z[k][...]=z[k].astype(float)-delta[k].astype(float)
                source=hashes(z)
                if arm=='local':
                    start=edit(z,0,True)
                elif arm in ('replay','full'):
                    start=edit(z,1)
                else:
                    start=observe(z)
                trials[arm]=dict(source=source,steps=[start]+follow(z))
            finally:
                reset(z)
            assert all(not v.any() for v in z.values())
        assert sources==dict(first=hashes(base),both=hashes(state),delta=hashes(delta))
        control=net.start(model.p,8)
        fresh=teach(control)
        ref=[edit(control,1)]+follow(control)
        sizes={k:v.nbytes//8 for k,v in base.items()}
        assert sum(v.nbytes for v in delta.values())//8==sum(sizes[k] for k in keys)
        model.check()
        assert fingerprint(model.p)==initial
    finally:
        for z in (base,delta,control,state):
            if z:
                reset(z)
    assert all(not v.any() for z in (base,delta,control,state) for v in z.values())
    save(dest,str(seed)+'.json.gz',dict(seed=seed,first=first,a=a,b=b,fresh=fresh,ref=ref,items=items,
                    sizes=sizes,sources=sources,trials=trials,bytes=memory,weights=initial,
                    projection=model.projection,extra=model.extra))
    print('Checked selective reversal',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,base,gate,seed,trained,fit=sys.argv[1:]
    run(Path(dest),Path(base),Path(gate),int(seed),Path(trained),read(Path(fit)))
