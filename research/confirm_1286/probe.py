"""Compare delayed feedback policies on isolated live fast weights."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from confirm_1286.train import ARMS,MUTE,read,save
from livewrite_1285.train import gold
from livewrite_1285.probe import inspect,write,ARMS as BATCH
from response_1267.probe import Reader,check,net,stamp,reset,np,fingerprint
from cycle_1268.stream import layout
assert len(ARMS)==len(BATCH)


def reply(arm,packet,versions,now,answer):
    old,seen=packet
    if answer is None:
        return None,'missing'
    if arm=='explicit' or (arm=='fallback' and old[0]==old[1]):
        target=int(not answer)
    elif old[0]==old[1]:
        return None,'tie'
    else:
        target=int(not answer)
    if arm=='global':
        stale=versions!=seen
    elif arm=='value':
        stale=old[target]!=now[target]
    elif arm=='blind':
        stale=False
    else:
        stale=versions[target]!=seen[target]
    return (None,'stale') if stale else (target,'confirmed')


def respond(event,turn,arm,now,versions,pending,teacher):
    if 'prompt' in event:
        a,b=event['shared'],event['contains']
        if arm=='oracle':
            v=gold()[event['prompt']-1]
            return (v if v<2 else None),'given',None
        if a==b:
            return (a if a<2 else None),'agree',None
        if arm=='silent':
            return None,'skip',None
        pending[turn]=(now.copy(),versions.copy())
        direct=arm=='explicit' or (arm=='fallback' and now[0]==now[1])
        teacher[turn]=(gold()[event['prompt']-1],direct)
        return None,'ask-target' if direct else 'ask-value',None
    ref=event['reply']
    if ref not in pending:
        return None,'inactive',None
    packet=pending.pop(ref)
    target,direct=teacher.pop(ref)
    old=packet[0]
    # Simulator answers against the recorded snapshot, never the current values.
    answer=None if ref==MUTE else (target==0 if direct else old[target]==old[0])
    dest,reason=reply(arm,packet,versions,now,answer)
    return dest,reason,answer


def run(dest,base,gate,seed,trained,fit):
    check()
    model=Reader(base,gate,seed,'cue',trained)
    items=[layout(0)[2],layout(1)[6],layout(0)[7],layout(1)[2]]
    assert len({tuple(x) for x in items})==4
    state=net.start(model.p,len(ARMS))
    initial=fingerprint(model.p)
    memory=sum(v.nbytes for v in state.values())//len(ARMS)
    steps=[]
    versions=[[0,0] for _ in ARMS]
    buffers=[({}, {}) for _ in ARMS]
    now=[[] for _ in ARMS]
    stream=fit[str(seed)]
    try:
        for i in range(len(stream)+4):
            check()
            if i<4:
                value=(i+int(seed==283000))%4
                decisions=[(i,'init',None)]*len(ARMS)
            else:
                event=stream[i-4]
                value=event['value']
                decisions=[respond(event,i-3,a,now[j],versions[j],*buffers[j]) for j,a in enumerate(ARMS)]
            choices=[r[0] for r in decisions]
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
            for j,k in enumerate(choices):
                now[j]=np.array(readings[j]['score']).sum(1).argmax(1).tolist()[:2]
                if i>=4 and k is not None:
                    versions[j][k]+=1
            steps.append(dict(decisions=decisions,value=value,destinations=choices,before=before,after=after,stats=stats,reads=readings))
        assert not any(p or q for p,q in buffers)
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
