"""One real reader and one table. Checkpoint before receipt eleven, including the open request."""
import random, sys
import run1188 as run

CORE=run.ROOT/'core/journey'
if not CORE.is_dir():CORE=run.ROOT/'github_core/core/journey'
sys.path[:0]=[str(CORE),str(run.HERE.parent/'occupancy_1184')]
from person import Backbone, public_seed
from journey import world
from reader import Reader


def course(seed):
    rng=random.Random(seed+1000000)
    keys=rng.sample(range(96),39)
    old=[rng.randrange(4) for _ in range(38)]
    claims=[(x+rng.randrange(1,4))%4 for x in old[:32]]
    return dict(keys=keys,old=old,claims=claims)


def journey(out,seed,b,mode,weights,checkpoint=None):
    env=world(seed)
    c=course(seed)
    keys,old,claims=c['keys'],c['old'],c['claims']
    notices=run.scene(seed,'return')
    frames=[]
    if checkpoint is None:
        r=Reader(mode,seed,b)
        h=run.initial()
        pending=[]
        outstanding=[]
        request=None
    else:
        data=checkpoint['body']
        assert run.digest(data)==checkpoint['sha256'] and data['model']==run.digest([weights[m]['weights'] for m in ('full','dual','direct')])
        r=Reader.restore(data['reader'],mode,seed,b)
        h,pending,request=data['h'],data['pending'],data['request']
        outstanding=data['outstanding'].copy()
        assert data['step']==10 and request is not None

    def snapshot(step):
        data=dict(reader=r.snapshot(),h=h.copy(),pending=pending.copy(),outstanding=outstanding.copy(),request=request,
                  step=step,model=run.digest([weights[m]['weights'] for m in ('full','dual','direct')]))
        return dict(body=data,sha256=run.digest(data))

    def record(name,step,action=None):
        run.guard(out)
        idx=list(range(39)) if name!='receipt' or step in (10,15) else [2*step,2*step+1,32,33,34,35,38]
        raw=r.read([keys[i] for i in idx])
        shown=[-2 if i in pending else x for i,x in zip(idx,raw)]
        rules=r.person.transitions([x[:3] for x in env['novel']]).tolist()
        frames.append(dict(name=name,snapshot=snapshot(step),idx=idx,raw=raw,shown=shown,rules=rules,action=action))

    if checkpoint is None:
        record('birth',-1)
        r.person.teach_rules([x[:3] for x in env['train']],[x[3] for x in env['train']])
        record('rules',-1)
        ok=r.teach(keys[:36],old[:36])
        record('teach',-1,dict(ok=ok))
    for t in range(0 if checkpoint is None else 10,16):
        pair,tie,truth=notices[t]
        if request is None:
            j,p,scores=run.decision(h,pair,tie,weights,comparison=False)
            request=dict(pair=pair,claims=claims[2*t:2*t+2],j=j,p=p,score=scores[0],pause=scores[0]>0)
        if t==10 and checkpoint is None:
            record('waiting',t)
            saved=frames[-1]['snapshot']
        j=request['j']
        i=2*t+j
        y=truth[j]
        ok=r.teach([keys[i]],[request['claims'][j]]) if y else False
        outstanding.append(2*t+1-j)
        if request['pause']:
            pending.append(2*t+1-j)
        h=run.update(h,request['pair'][j],y,weights)
        action=dict(request=request,y=y,ok=ok)
        request=None
        record('receipt',t,action)
    prior=frames[-1]
    copy=Reader.restore(prior['snapshot']['body']['reader'],mode,seed,b)
    copy.person.events.clear()
    intervention=copy.read(keys)
    # Out of budget: externally provide all remaining decisions, including non-paused ones.
    unverified=outstanding.copy()
    assert len(unverified)==16
    changed=[i for i in unverified if notices[i//2][2][i%2]]
    ok=r.teach([keys[i] for i in changed],[claims[i] for i in changed]) if changed else True
    if ok:
        pending=[]
        outstanding=[]
    record('settle',16,dict(unverified=unverified,changed=changed,ok=ok))
    ok=r.teach(keys[36:38],old[36:38])
    record('continue',17,dict(ok=ok))
    result=dict(frames=frames,no_log_unmasked=intervention)
    if checkpoint is None:

        return result,saved
    return result


def run_stage(out,seed,stage):
    b=Backbone(public_seed(seed))
    weights=run.load(out/'fit.json.gz')['models']
    result={}
    if stage=='life':
        checkpoints={}
        for mode in ('bitmap','table'):
            result[mode],checkpoints[mode]=journey(out,seed,b,mode,weights)
        run.dump(out/'life.json.gz',dict(seed=seed,shared=b.size+b.index_size,course=course(seed),traces=result))
        run.dump(out/'checkpoint.json',dict(seed=seed,data=checkpoints,sha256=run.digest(checkpoints)))
    else:
        saved=run.load(out/'checkpoint.json')
        assert saved['seed']==seed and saved['sha256']==run.digest(saved['data'])
        for mode in ('bitmap','table'):
            result[mode]=journey(out,seed,b,mode,weights,saved['data'][mode])
        run.dump(out/'resume.json.gz',dict(seed=seed,traces=result))
    print(stage,seed,flush=True)
