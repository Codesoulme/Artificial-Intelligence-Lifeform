"""Six selected answers are read back from isolated four-layer states."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from ordered_1352.train import teacher,read,save,predictions,select,decide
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
    matrix=predictions(cfg['pool'])
    tests=predictions(cfg['test'])
    asked=[[] for _ in range(8)]
    last=[[] for _ in range(8)]
    steps=[]
    try:
        for i in range(24):
            check()
            questions=[]
            if i<6:
                choices=[i]*8
                questions=[select(matrix,ids,r[:i]) for ids,r in zip(asked,last)]
                values=[teacher(p,cfg['pool'][q]) for p,q in zip(cfg['people'],questions)]
                for ids,q in zip(asked,questions):
                    ids.append(q)
            elif i<8:
                choices=[i]*8
                values=[i-6]*8
            else:
                choices=[decide(matrix,ids,r[:6],tests[i-8],turn) for ids,r in zip(asked,last)]
                values=[(i+turn+2)%4]*8

            before=[stamp(state,j) for j in range(8)]
            stats=[None]*8
            for value in sorted(set(values)):
                active=[k if v==value else None for k,v in zip(choices,values)]
                evidence=write(model,state,items,active,value,min(i+1,8),i<8)
                for j,k in enumerate(active):
                    if k is not None:
                        stats[j]=evidence[j]
            after=[stamp(state,j) for j in range(8)]
            assert all(before[j]==after[j] for j,k in enumerate(choices) if k is None)
            readings=inspect(model,state,items)
            last=[np.asarray(r['score']).sum(1).argmax(1).tolist() for r in readings]
            steps.append(dict(questions=questions,values=values,destinations=choices,before=before,after=after,stats=stats,reads=readings))
        model.check()
        assert fingerprint(model.p)==initial
    finally:
        reset(state)
    assert all(not v.any() for v in state.values())
    save(dest,str(seed)+'.json.gz',dict(seed=seed,steps=steps,items=items,bytes=memory,
                    weights=initial,projection=model.projection,extra=model.extra))
    print('Checked isolated active writes',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,base,gate,seed,trained,fit=sys.argv[1:]
    run(Path(dest),Path(base),Path(gate),int(seed),Path(trained),read(Path(fit)))
