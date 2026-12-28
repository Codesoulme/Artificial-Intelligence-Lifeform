"""Read the two acquired polarities from the same fast state that stores the edits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from repair_1288.train import ARMS,read,save
from repair_1288.traceback_edits import Journal,apply_edit
from livewrite_1285.probe import inspect,write,ARMS as BATCH
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint
from cycle_1268.stream import layout
assert len(ARMS)==len(BATCH)


def run(dest,base,gate,seed,trained,fit):
    check()
    model=Reader(base,gate,seed,'cue',trained)
    items=[layout(0)[2],layout(1)[6],layout(0)[7],layout(1)[2]]
    assert len({tuple(x) for x in items})==4
    state=net.start(model.p,len(ARMS))
    initial=fingerprint(model.p)
    memory=sum(v.nbytes for v in state.values())//len(ARMS)
    steps=[]
    turn=int(seed==283000)
    seq=fit[str(seed)]
    stream=seq['stream']
    book=Journal(seq['initial'])
    last=[[] for _ in ARMS]
    traces=[None]*len(ARMS)
    try:
        for i in range(34):
            check()
            if 4<=i<16:
                book.append(stream[i-4])
            choices=[]
            values=[]
            for j,a in enumerate(ARMS):
                mode,flip=a[:-1],int(a[-1])
                prev=last[j]
                k=v=None
                if i<2 or i==16:
                    k=flip if i==16 else i
                    feedback=(k^turn)^int(i<2 and k==flip)
                    v=seq['phrases'][k]['options'].index(feedback)
                elif i<4:
                    k=i
                    v=seq['initial'][k-2]
                elif i<16 or i>=31:
                    step=i-4 if i<16 else i-19
                    addr,v=apply_edit(stream[step],prev[2:],prev[:2])
                    k=addr+2
                elif mode=='slice' and i<19:
                    if i==17:
                        traces[j]=book.recover(prev[:2])
                    addr=i-17
                    value=traces[j]['values'][addr]
                    if value!=prev[addr+2]:
                        k,v=addr+2,value
                elif mode=='full' and i<19:
                    k=i-15
                    v=seq['initial'][k-2]
                elif i>=19:
                    edit=stream[i-19]
                    if mode=='full' or (mode=='affected' and edit['slot']==flip):
                        addr,v=apply_edit(edit,prev[2:],prev[:2])
                        k=addr+2
                choices.append(k)
                values.append(v)
            snapshot={k:v.copy() for k,v in state.items()}
            before=[stamp(state,j) for j in range(len(ARMS))]
            stats=[None]*len(ARMS)
            for value in sorted(set(values)-{None}):
                active=[k if v==value else None for k,v in zip(choices,values)]
                evidence=write(model,state,items,active,value,min(i+1,4),i<4)
                for j,k in enumerate(active):
                    if k is not None:
                        stats[j]=evidence[j]
            after=[stamp(state,j) for j in range(len(ARMS))]
            for j,k in enumerate(choices):
                if k is None:
                    assert before[j]==after[j] and stats[j] is None
                    assert all(np.array_equal(v[j],snapshot[p][j]) for p,v in state.items())
            reset(snapshot)
            readings=inspect(model,state,items)
            last=[np.asarray(r['score']).sum(1).argmax(1).tolist() for r in readings]
            steps.append(dict(values=values,destinations=choices,before=before,after=after,stats=stats,reads=readings))
        model.check()
        assert fingerprint(model.p)==initial
    finally:
        reset(state)
    assert all(not v.any() for v in state.values())
    save(dest,str(seed)+'.json.gz',dict(seed=seed,arms=list(ARMS),traces=traces,items=items,steps=steps,bytes=memory,
                                       weights=initial,projection=model.projection,extra=model.extra))
    print('Checked live fast states and discarded private arrays.',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,base,gate,seed,trained,fit=sys.argv[1:]
    run(Path(dest),Path(base),Path(gate),int(seed),Path(trained),read(Path(fit)))
