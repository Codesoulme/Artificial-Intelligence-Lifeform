"""Select rollback targets from reads and indirect observations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from pairloc_1367.train import read,save,fit as learn,SEEDS,examples,decisions,MAIN
from livewrite_1285.probe import inspect,write,ARMS as BATCH
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint
from cycle_1268.stream import layout


def run(dest,base,gate,seed,trained,fit):
    check()
    model=Reader(base,gate,seed,'cue',trained)
    netdata=learn(fit,fit['seeds'][SEEDS.index(seed)])
    panels={}
    for label,params in fit['panels'].items():
        if label!='live':
            records=examples(*params)
            visible=[dict(old=x['old'],now=x['now'],obs=x['obs']) for x in records]
            panels[label]={m:decisions(netdata,visible,m) for m in [MAIN,'raw','hidden']}
    cfg=examples(*fit['panels']['live'])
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
    def values(step,j):
        return np.array(step['reads'][j]['score'])[:6].sum(1).argmax(1).tolist()
    def marks_of(z,keys):
        return [fingerprint({k:z[k][j:j+1] for k in keys}) for j in range(8)]
    try:
        first=[apply(state,[i]*8,[x['old'][i] for x in cfg],i+1,True) for i in range(6)]
        control={k:state[k].copy() for k in ['m2.F2','m4.F2']}
        before=marks_of(control,control)
        edits=[apply(state,[i]*8,[x['now'][i] for x in cfg],6,False) for i in range(6)]
        visible=[dict(old=values(first[-1],j),now=values(edits[-1],j),obs=x['obs']) for j,x in enumerate(cfg)]
        panels['live']={m:decisions(netdata,visible,m) for m in [MAIN,'raw','hidden']}
        pick=[x['choice'] for x in panels['live'][MAIN]]
        untouched=marks(state)
        current=marks_of(state,control)
        for j,k in enumerate(pick):
            if k is not None:
                for name in control:
                    state[name][j]=control[name][j]
        restored=marks_of(state,control)
        begin=marks(state)
        again=[]
        for i in range(6):
            dests=[i if k is not None and k!=i else None for k in pick]
            again.append(apply(state,dests,[x['now'][i] for x in cfg],6,False))
        assert all(marks(state)[j]==untouched[j] for j,k in enumerate(pick) if k is None)
        model.check()
        assert fingerprint(model.p)==initial
    finally:
        reset(state)
        if control:
            reset(control)
    assert all(not v.any() for z in (state,control) for v in z.values())
    save(dest,str(seed)+'.json.gz',dict(seed=seed,first=first,edits=edits,again=again,items=items,
                    before=before,current=current,restored=restored,begin=begin,
                    nets=netdata,panels=panels,bytes=memory,weights=initial,
                    projection=model.projection,extra=model.extra))
    print('Checked indirect revision',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,base,gate,seed,trained,fit=sys.argv[1:]
    run(Path(dest),Path(base),Path(gate),int(seed),Path(trained),read(Path(fit)))
