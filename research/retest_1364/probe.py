"""Measure the fate of a restored state under common later writes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from retest_1364.train import read,save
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
    def diff():
        return {k:np.abs(state[k]-v).reshape(8,-1).max(1).tolist() for k,v in control.items()}
    try:
        first=[apply(state,[i]*8,[p['values'][i] for p in cfg],i+1,True) for i in range(6)]
        control={k:v.copy() for k,v in state.items()}
        assert marks(control)==first[-1]['after']
        positions=[p['pos'] for p in cfg]
        edits=[]
        for i in range(4):
            src=[p['values'][p['pos']] for p in cfg]
            edits.append(apply(state,positions,[[1-x,2,1-x,x][i] for x in src],6,False))
            assert marks(control)==first[-1]['after']
        gaps=[diff()]
        left=[]
        right=[]
        for i,(k,v) in enumerate([(6,3),(7,2),(6,0),(7,1)]):
            left.append(apply(control,[k]*8,[v]*8,min(7+i,8),i<2))
            right.append(apply(state,[k]*8,[v]*8,min(7+i,8),i<2))
            gaps.append(diff())
        model.check()
        assert fingerprint(model.p)==initial
    finally:
        reset(state)
        if control:
            reset(control)
    assert all(not v.any() for z in (state,control) for v in z.values())
    save(dest,str(seed)+'.json.gz',dict(seed=seed,first=first,edits=edits,control=left,live=right,
                    gaps=gaps,items=items,bytes=memory,weights=initial,projection=model.projection,extra=model.extra))
    print('Checked restored branches',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,base,gate,seed,trained,fit=sys.argv[1:]
    run(Path(dest),Path(base),Path(gate),int(seed),Path(trained),read(Path(fit)))
