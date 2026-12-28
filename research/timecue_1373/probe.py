"""Select rollback targets from reads and indirect observations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from timecue_1373.train import read,save,SEEDS,examples,run_panel,MAIN,archive
from livewrite_1285.probe import inspect,write,ARMS as BATCH
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint
from cycle_1268.stream import layout


def run(dest,base,gate,seed,trained,fit):
    check()
    model=Reader(base,gate,seed,'cue',trained)
    table=archive('multiedit_1368',str(seed)+'.json.gz')['nets']['prob']
    netdata=fit['model']
    panels={name:run_panel(fit,name,netdata,table) for name in fit['panels'] if name!='live'}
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
        visible=[(values(first[-1],j),values(edits[-1],j)) for j in range(8)]
        panels['live']=run_panel(fit,'live',netdata,table,visible)
        branches={}
        checkpoint=marks(state)
        for arm in ('before',MAIN):
            pick=[x[arm]['undo'] for x in panels['live']]
            copy={k:v.copy() for k,v in state.items()}
            try:
                current=marks_of(copy,control)
                for j,k in enumerate(pick):
                    if k:
                        for name in control:
                            copy[name][j]=control[name][j]
                restored=marks_of(copy,control)
                begin=marks(copy)
                again=[]
                for i in range(6):
                    dests=[i if k and i not in k else None for k in pick]
                    again.append(apply(copy,dests,[x['now'][i] for x in cfg],6,False))
                assert all(marks(copy)[j]==checkpoint[j] for j,k in enumerate(pick) if not k)
                assert marks(state)==checkpoint
                branches[arm]=dict(current=current,restored=restored,begin=begin,again=again)
            finally:
                reset(copy)
            assert all(not x.any() for x in copy.values())
        model.check()
        assert fingerprint(model.p)==initial
    finally:
        reset(state)
        if control:
            reset(control)
    assert all(not v.any() for z in (state,control) for v in z.values())
    save(dest,str(seed)+'.json.gz',dict(seed=seed,first=first,edits=edits,branches=branches,items=items,
                    before=before,
                    nets=netdata,panels=panels,bytes=memory,weights=initial,
                    projection=model.projection,extra=model.extra))
    print('Checked paired temporal decisions',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,base,gate,seed,trained,fit=sys.argv[1:]
    run(Path(dest),Path(base),Path(gate),int(seed),Path(trained),read(Path(fit)))
