"""Use the selected feedback address to drive live content writes."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from address_1297.train import address,teacher,read,save
from livewrite_1285.probe import inspect,write,ARMS as BATCH
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint
from cycle_1268.stream import layout


def route(bits,readout,turn):
    pos=address(bits)
    value=readout[pos]
    return 16+(turn^value) if value in (0,1) else None


def simulate(model,items,turn,d,fit):
    state=net.start(model.p,len(BATCH))
    assert len(BATCH)==8
    steps=[]
    last=[]
    try:
        for i in range(47):
            check()
            if i<18:
                choices=[i]*8
                values=[2 if i<16 else i-16]*8
            elif i<21 or i in (33,34):
                source=d if i<21 else 1-d
                case=fit[source]
                ix=case['teach'][i-18] if i<21 else case['later'][i-33]
                choices=[address(case['bits'][ix])]*8
                values=[b^int(i==34) for b in teacher(source,case['objects'][ix])]
            else:
                target=1-d if i<33 else d
                ix=i-21 if i<33 else i-35
                choices=[route(fit[target]['bits'][5+ix],r,turn) for r in last]
                values=[(i+turn)%4]*8
            before=[stamp(state,j) for j in range(8)]
            stats=[None]*8
            for value in sorted(set(values)):
                active=[k if v==value else None for k,v in zip(choices,values)]
                evidence=write(model,state,items,active,value,min(i+1,18),i<18)
                for j,k in enumerate(active):
                    if k is not None:
                        stats[j]=evidence[j]
            after=[stamp(state,j) for j in range(8)]
            assert all(before[j]==after[j] for j,k in enumerate(choices) if k is None)
            readings=inspect(model,state,items)
            last=[np.asarray(r['score']).sum(1).argmax(1).tolist() for r in readings]
            steps.append(dict(values=values,destinations=choices,before=before,after=after,stats=stats,reads=readings))
    finally:
        reset(state)
    assert all(not v.any() for v in state.values())
    return dict(steps=steps)


def run(dest,base,gate,seed,trained,fit):
    check()
    model=Reader(base,gate,seed,'cue',trained)
    slots=layout(0)+layout(1)
    items=(slots if seed==282000 else slots[::-1])+[[17,25,34],[17,25,35]]
    assert len(set(map(tuple,items)))==18
    initial=fingerprint(model.p)
    groups=[]
    for n in range(2):
        groups.append(simulate(model,items,int(seed==283000),n,fit))
        model.check()
        assert fingerprint(model.p)==initial
    save(dest,str(seed)+'.json.gz',dict(seed=seed,groups=groups,items=items,
                    weights=initial,projection=model.projection,extra=model.extra))
    print('Checked two tasks on independent fast states.',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,base,gate,seed,trained,fit=sys.argv[1:]
    run(Path(dest),Path(base),Path(gate),int(seed),Path(trained),read(Path(fit)))
