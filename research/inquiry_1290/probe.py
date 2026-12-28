"""Read the two acquired polarities from the same fast state that stores the edits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from inquiry_1290.train import ARMS,read,save
from inquiry_1290.adapt import policy
from livewrite_1285.probe import inspect,write,ARMS as BATCH
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint
from cycle_1268.stream import layout
assert len(ARMS)==len(BATCH)


def simulator(q,turn):
    bit=[1,0,0,1,0,0,1,1,1,0,0,1,0,1,1,0,0,1,1,0,0,1,0,1,0,1,0,1,1,0,0,0,1,0,1,1,0,1,0,1,1,0,0,1][q]
    order=q if q<24 else q-24
    return 1^bit^(order//2%2)^turn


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
    seq=case['support']
    feedback=[]
    policies=[]
    for arm in ARMS:
        picked=case['picks'][arm]
        seen=[[q,simulator(q,turn)] for q in picked]
        feedback.append(seen)
        policies.append(policy(arm,case['rows'],seen,fit['calibration']['threshold']))
    last=[[] for _ in ARMS]
    try:
        for i in range(48):
            check()
            answers=[None]*len(ARMS)
            if i<2:
                key=i%2
                choices=[key]*len(ARMS)
                values=[]
                for j,a in enumerate(ARMS):
                    yes=key==turn
                    answers[j]=yes
                    response=int(not yes)
                    bit=seq[key]['options'].index(response)
                    values.append(bit)
            elif i<4:
                choices=[i]*len(ARMS)
                values=[(i+turn)%4]*len(ARMS)
            else:
                q=i-4
                rec=case['rows'][q]
                values=[([1,3,2,0,3,1,2,1,0,3][q%10]+turn)%4]*len(ARMS)
                selected=[]
                for j,a in enumerate(ARMS):
                    slot=policies[j][q]
                    if a=='oracle':
                        x=simulator(q,turn)
                    elif slot is None:
                        x=None
                    else:
                        x=rec['options'][last[j][slot^turn]]
                    selected.append(x)
                choices=[x+2 if x is not None else None for x in selected]
            snapshot={k:v.copy() for k,v in state.items()}
            before=[stamp(state,j) for j in range(len(ARMS))]
            stats=[None]*len(ARMS)
            for value in sorted(set(values)):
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
    save(dest,str(seed)+'.json.gz',dict(seed=seed,arms=list(ARMS),feedback=feedback,policies=policies,items=items,steps=steps,bytes=memory,
                                       weights=initial,projection=model.projection,extra=model.extra))
    print('Checked live fast states and discarded private arrays.',seed)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest,base,gate,seed,trained,fit=sys.argv[1:]
    run(Path(dest),Path(base),Path(gate),int(seed),Path(trained),read(Path(fit)))
