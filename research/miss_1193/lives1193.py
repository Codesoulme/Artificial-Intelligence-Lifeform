"""Run the same request stream through five personal memories. Resume from an open query."""
import run1193 as exp
import planner1193 as planner
from individual import Reader, public_seed, Backbone, course, world
from person import Person, digest

MODES=('bitmap','gate_table','table','frozen','online')


def journey(out,seed,arm,mode,b,checkpoint=None):
    model=exp.load(exp.FROZEN)['history'][-1]
    env=world(seed);c=course(seed);keys=c['keys'];old=c['old'];claims=c['claims']
    rows=exp.scene(seed,arm);frames=[]
    kind={'bitmap':'bitmap','gate_table':'table'}.get(mode)
    shared=b if mode=='frozen' else None
    if checkpoint is not None:
        body=checkpoint['body'];assert exp.digest(body)==checkpoint['sha256']
        assert (body['mode'],body['step'],body['seed'])==(mode,8,seed)
        state=body['memory'];q=body['request'];assert q and body['relation']['model']==exp.digest(model)
        s=body['relation'];pending=body['pending'].copy();unseen=body['unseen'].copy()
    else:
        s=planner.start(model);pending=[];unseen=[];q=None
    if kind:
        reader=Reader.restore(state,kind,seed,b) if checkpoint else Reader(kind,seed,b)
        p=reader.person
    else:
        p=Person.restore(state,digest(state),mode,seed,shared) if checkpoint else Person(mode,seed,shared)

    def teach(ids,values):
        if not ids:return None
        addrs=[keys[i] for i in ids]
        if kind:return bool(reader.teach(addrs,values))
        p.lesson(addrs,values);return bool(p.events[-1]['written'])

    def record(name,t,action=None):
        exp.guard(out)
        mem=reader.snapshot() if kind else p.state()
        body=dict(seed=seed,mode=mode,step=t,memory=mem,relation=s,request=q,
                  pending=pending.copy(),unseen=unseen.copy())
        snap=dict(body=body,sha256=exp.digest(body))
        raw=reader.read(keys) if kind else p.directions(keys).tolist()
        rules=p.transitions([x[:3] for x in env['novel']]).tolist()
        frames.append(dict(name=name,snapshot=snap,raw=raw,rules=rules,action=action,
                           shown=[-2 if i in pending else v for i,v in enumerate(raw)]))

    if checkpoint is None:
        record('birth',-1)
        p.teach_rules([v[:3] for v in env['train']],[v[3] for v in env['train']]);record('rules',-1)
        record('teach',-1,teach(range(36),old[:36]))
    for t in range(8 if checkpoint else 0,16):
        pair,j,truth=rows[t]
        if q is None:
            q=planner.plan(t,pair,j,s,model);q.update(pair=pair,claims=claims[2*t:2*t+2])
        if t==8:
            record('waiting',t)
            if checkpoint:assert frames[-1]['snapshot']==checkpoint
        ids=q['check'];answers=[truth[i] for i in ids]
        to_write=[i for i,y in zip(ids,answers,strict=True) if y]
        ok=teach([2*t+i for i in to_write],[q['claims'][i] for i in to_write])
        missed=[2*t+i for i in (0,1) if i not in ids];unseen.extend(missed)
        pause=[q['pause'][answers[0]]] if len(ids)==1 else q['pause']
        pending.extend(i for i,flag in zip(missed,pause,strict=True) if flag)
        s=planner.receive(s,q,answers,model);act=dict(plan=q,answers=answers,paused=pause,ok=ok);q=None
        record('receipt',t,act)
    assert len(unseen)==16
    changed=[i for i in unseen if rows[i//2][2][i%2]]
    ok=teach(changed,[claims[i] for i in changed]);extra=unseen.copy()
    if ok is not False:pending=[];unseen=[]
    record('settle',16,dict(extra=extra,changed=changed,ok=ok))
    record('continue',17,teach([36,37],old[36:38]))
    record('revise',18,teach([36,37],[(i+1)%4 for i in old[36:38]]))
    return dict(frames=frames,personal=p.places.nbytes+p.gate.nbytes+(12 if mode=='bitmap' else 0))


def batch(out,stage,seeds):
    k=int(stage[-1]);restore=stage.startswith('resume');file=out/f'open{k}.json'
    saved=exp.load(file) if restore else {}
    outputs={}
    for i in [k]:
        seed=seeds[i];arm=exp.LIVES[i];exp.guard(out)
        b=Backbone(public_seed(seed));traces={}
        for m in MODES:
            traces[m]=journey(out,seed,arm,m,b,saved[str(seed)][m] if restore else None)
        outputs[seed]=dict(arm=arm,traces=traces,shared=b.size+b.index_size,course=course(seed))
        if not restore:saved[seed]={m:v['frames'][11]['snapshot'] for m,v in traces.items()}
        print(stage,seed,arm,flush=True)
    if not restore:exp.dump(file,saved)
    exp.dump(out/(stage+'.json.gz'),outputs)
