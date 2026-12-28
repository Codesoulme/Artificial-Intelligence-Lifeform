"""Read the two acquired polarities from the same fast state that stores the edits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from causal_1291.train import ARMS,read,save
from causal_1291.stream import Controller
from livewrite_1285.probe import inspect,write,ARMS as BATCH
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint
from cycle_1268.stream import layout
assert len(ARMS)==len(BATCH)


def simulator(q,case):
    if q<14:
        bit=[1,0,0,1,0,0,1,1,1,0,0,1][case['order'][q]]
    elif q<26:
        bit=[0,1,1,0,0,1,1,0,1,0,0,1][q-14]
    else:
        bit=[0,1,0,1,1,0,0,0,1,0,1,1,0,1,0,1,1,0,0,1][q-26]
    return case['rows'][q]['options'][bit]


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
    case=fit[str(seed)]
    controllers=[Controller(a,fit['threshold'],case.get(a,())) for a in ARMS]
    last=[[] for _ in ARMS]
    try:
        for i in range(64):
            check()
            answers=[None]*len(ARMS)
            choices=[]
            values=[]
            if i<4:
                choices=[i]*len(ARMS)
                values=[0 if i<2 else (i+turn)%4]*len(ARMS)
            else:
                q=(i-4)//2 if i<32 else i-18
                rec=case['rows'][q]
                for j,c in enumerate(controllers):
                    key=v=None
                    if i<32 and i%2==0:
                        if c.ask(q,rec,last[j]):
                            key=len(c.memory)
                            answers[j]=simulator(q,case)
                            v=rec['options'].index(answers[j])
                            c.memory.append(rec)
                    else:
                        if c.arm=='oracle':
                            key=2+simulator(q,case)
                        else:
                            bit=int(c.evaluate(rec,last[j])>0)
                            key=2+rec['options'][bit]
                        v=([1,3,2,0,3,1,2,1,0,3][q%10]+turn)%4
                    choices.append(key)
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
            steps.append(dict(values=values,answers=answers,destinations=choices,before=before,after=after,stats=stats,reads=readings))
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
