"""Separate scalar replay for all decisions. Inspect checkpoint, parameter edits and answer masking."""
import math, sys, hashlib
import numpy as np
import run1185 as r
from individual import CORE, Backbone, public_seed, world, course, Reader


FIELDS='checks verified_true paused paused_true missed wrong kept_correct false_write brier cost'.split()


def inspect(rows,policy,trace,models):
    variant,schedule=policy.split('_')
    name=variant if variant in r.MODELS else 'joint'
    h=[0.]*4
    hist=[[] for _ in h]
    clicks=defer=true_defer=miss=0
    brier=0.
    states=[]
    for (pair,tie,truth),(j,pause,y,p0,p1) in zip(rows,trace,strict=True):
        if name in ('local','joint'):
            a,b,c,d,e,f,u,v=models[name]['weights']
            p=[1/(1+math.exp(-u*h[k]-v)) for k in pair]
        elif name=='count':
            p=[(sum(hist[k])+1)/(len(hist[k])+2) for k in pair]
        else:
            p=[sum(x*2**(-i-1) for i,x in enumerate(reversed(hist[k])))+.5**(len(hist[k])+1) for k in pair]
        assert abs(p0-p[0])+abs(p1-p[1])<1e-12
        preferred=tie
        if schedule!='fixed' and min(p)<.25 and p[0]!=p[1]:preferred=int(p[1]>p[0])
        assert j==preferred and y==truth[j]
        x=1-j
        assert pause==int(variant=='pause' or (variant!='keep' and p[x]>.25))
        clicks+=y
        defer+=pause
        true_defer+=pause*truth[x]
        miss+=truth[x]
        brier+=(truth[x]-p[x])**2
        selected=pair[j]
        hist[selected].append(y)
        if name in ('local','joint'):
            for k in range(4):
                if k==selected:h[k]=math.tanh(a*h[k]+b*(2*y-1)+c)
                elif name=='joint':h[k]=math.tanh(d*h[k]+e*(2*y-1)+f)
            states.append(h.copy())
    wrong=miss-true_defer
    return [16,clicks,defer,true_defer,miss,wrong,16-defer-wrong,0,brier,wrong+.25*defer],states


def verify_entity(out,seed,log,weights):
    ref=r.load(out/'life.json.gz')
    saved=r.load(out/'checkpoint.json')
    restart=r.load(out/'resume.json.gz')
    assert ref['seed']==restart['seed']==saved['seed']==seed
    assert r.digest(saved['data'])==saved['sha256']
    c=course(seed)
    assert c==ref['course']
    keys=c['keys']
    old=c['old']
    claims=c['claims']
    env=world(seed)
    b=Backbone(public_seed(seed))
    assert ref['shared']==b.size+b.index_size
    trace=log['traces']['joint_choose']
    totals,states=inspect(log['rows'],'joint_choose',trace,weights)
    report={}
    for mode in ('bitmap','table'):
        r.guard(out)
        real=ref['traces'][mode]
        frames=real['frames']
        assert [f['name'] for f in frames]==['birth','rules','teach']+['receipt']*7+['waiting']+['receipt']*9+['settle','continue']
        restore=restart['traces'][mode]
        assert frames[10]['snapshot']==saved['data'][mode]
        assert frames[11:]==restore['frames'] and real['no_log_unmasked']==restore['no_log_unmasked']
        pending=[]
        outstanding=[]
        expected=[-1]*39
        h=[0.]*4
        last=None
        retention=[]
        norm=0.
        edits=[]
        for n,frame in enumerate(frames):
            snap=frame['snapshot']; data=snap['body']
            assert r.digest(data)==snap['sha256'] and data['model']==r.digest(weights['joint']['weights'])
            reader=Reader.restore(data['reader'],mode,seed,b)
            model=reader.person
            name=frame['name']; t=data['step']; act=frame['action']
            assert (t==-1 if n<3 else t==n-3 if n<10 else t==7 if n==10 else t==n-4)
            allowed=[]
            if name=='teach':
                assert act['ok']
                expected[:36]=old[:36]
                allowed=keys[:36]
            if name in ('waiting','receipt'):
                j,pause,y,p0,p1=trace[t]
                i=2*t+j
                req=dict(pair=log['rows'][t][0],claims=claims[2*t:2*t+2],j=j,p=[p0,p1],pause=bool(pause))
                if name=='waiting':
                    assert req==data['request'] and act is None
                else:
                    assert act==dict(request=req,y=y,ok=bool(y))
                    h=states[t]
                    outstanding.append(2*t+1-j)
                    if pause:pending.append(2*t+1-j)
                    if y:
                        expected[i]=claims[i]
                        allowed=[keys[i]]
            if name=='settle':
                changed=[k for k in outstanding if log['rows'][k//2][2][k%2]]
                assert act==dict(changed=changed,unverified=outstanding,ok=True)
                for k in changed:expected[k]=claims[k]
                allowed=[keys[k] for k in changed]
                pending=[]; outstanding=[]
            if name=='continue':
                assert act['ok']
                expected[36:38]=old[36:38]
                allowed=keys[36:38]
            if name!='waiting':assert data['request'] is None
            assert h==data['h'] and pending==data['pending'] and outstanding==data['outstanding']
            mat=model.places
            if last is not None:
                changed=np.flatnonzero((mat!=last).reshape(96,-1).any(1)).tolist()
                assert set(changed)<=set(allowed)
                edits.append(changed)
            last=mat.copy()
            if mode=='bitmap':
                bits=int.from_bytes(reader.bits,'little')
                assert bits==sum(1<<key for key,v in zip(keys,expected) if v!=-1)
                norm=max(norm,float(np.linalg.norm(mat.astype(float))))
                assert norm<=3.6
                scores=b.b+np.linalg.norm(b.x,axis=1)[:,None]*(mat.astype(float)@b.readout)
                decoded=[int(scores[k].argmax()) if (bits>>k)&1 else -1 for k in keys]
            else:decoded=mat[keys].tolist()
            assert decoded==expected
            idx=frame['idx']
            assert frame['raw']==[expected[k] for k in idx]
            assert frame['shown']==[-2 if k in pending else expected[k] for k in idx]
            assert frame['rules']==model.transitions([q[:3] for q in env['novel']]).tolist()
            if n:
                if n==1:gate=model.gate.copy()
                assert np.array_equal(gate,model.gate)
                retention.append(sum(x==q[3] for x,q in zip(frame['rules'],env['novel'],strict=True)))
            if t==15:
                assert idx==list(range(39))
                assert real['no_log_unmasked']==expected and len(pending)==totals[2]
                truth=[claims[k] if log['rows'][k//2][2][k%2] else old[k] for k in range(32)]
                wrong=sum(a!=-2 and a!=v for a,v in zip(frame['shown'],truth))
                unmasked=sum(a!=v for a,v in zip(expected,truth))
                assert wrong==totals[5] and unmasked==totals[4]
                rejected=pending.copy()
        assert expected[:32]==truth and expected[32:]==old[32:]+[-1]
        report[mode]=dict(novel=retention[0],retained=min(retention[1:]),resumed=True,wrong=wrong,
            unmasked=unmasked,pending=rejected,checks=16,settlement_checks=16,continued=2,
            final_correct=38,untaught=expected[-1],peak=norm,edits=edits,
            personal=mat.nbytes+gate.nbytes+(12 if mode=='bitmap' else 0),
            snapshot=len(r.encode(saved['data'][mode])))
    assert all(x['shown']==y['shown'] and x['rules']==y['rules'] for x,y in zip(
        ref['traces']['bitmap']['frames'],ref['traces']['table']['frames'],strict=True))
    return dict(shared=ref['shared'],modes=report)


def run(out,pilot):
    fit=r.load(out/'fit.json.gz')
    assert fit['pilot']==pilot
    models=fit['models']
    assert len(fit['observations'])==(32 if pilot else 512)
    for i,row in enumerate(fit['observations']):
        assert row==[[pair[tie],truth[tie]] for pair,tie,truth in r.scene(246000+i,'train')]
    for name,model in models.items():
        assert len(model['loss'])==101 and model['gradient_error']<1e-7
        assert abs(r.gradient(np.array(model['weights']),np.array(fit['observations']),name=='joint')[0]-model['loss'][-1])<1e-10
    log=r.load(out/'events.json.gz')
    seeds=[246999] if pilot else list(range(247000,247128))
    assert list(map(int,log))==seeds
    scores={a:{p:[] for p in r.POLICIES} for a in r.ARMS}
    for seed in seeds:
        r.guard(out)
        dataset=log[str(seed)]
        for arm in r.ARMS:
            rows=dataset[arm]['rows']; traces=dataset[arm]['traces']
            assert rows==r.scene(seed,arm) and len(rows)==16
            assert [x[:2] for x in rows]==[x[:2] for x in dataset['stable']['rows']]
            if arm in ('swap','partial'):assert rows[:8]==dataset['stable']['rows'][:8]
            for policy in r.POLICIES:
                trace=traces[policy]
                if arm in ('swap','partial'):assert trace[:8]==dataset['stable']['traces'][policy][:8]
                result,_=inspect(rows,policy,trace,models)
                if policy.endswith('_joint'):
                    assert [x[0] for x in trace]==[x[0] for x in traces['joint_choose']]
                scores[arm][policy].append(result)
                if policy=='joint_choose':
                    flipped=[]
                    for (pair,tie,truth),a in zip(rows,trace):
                        other=truth.copy();other[1-a[0]]^=1
                        flipped.append([pair,tie,other])
                    assert r.episode(flipped,policy,models)==trace
    entity=verify_entity(out,seeds[0],log[str(seeds[0])]['swap'],models)
    rng=np.random.default_rng(1185)
    indices=rng.integers(0,len(seeds),(5000,len(seeds)))
    totals={};tests={};passed=True
    for arm,by in scores.items():
        totals[arm]={};tests[arm]={}
        for policy,items in by.items():
            z=np.array(items)
            totals[arm][policy]=dict(zip(FIELDS,z.sum(0).tolist()))
            diff=np.array(by['joint_choose'])[:,-1]-z[:,-1]
            ci=np.quantile(diff[indices].mean(axis=1),[.025,.975]).tolist()
            tests[arm][policy]=dict(delta=float(diff.sum()),mean=float(diff.mean()),ci=ci,
                wins=int((diff<0).sum()),ties=int((diff==0).sum()))
            if arm in ('stable','swap') and policy in ('count_choose','exp_choose','joint_fixed'):
                passed &= ci[1]<0
            if arm in ('partial','flat') and policy=='count_choose':passed &= float(diff.mean())<=0
    paths=[r.HERE/f for f in ('PLAN.md','run1185.py','individual.py','audit.py')]
    paths+=[r.HERE.parent/'occupancy_1184/reader.py']+[CORE/f for f in ('journey.py','person.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    sources={p.relative_to(r.ROOT).as_posix().removeprefix('github_core/'):hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths}
    report=dict(pilot=pilot,passed=bool(passed and not pilot),scores=scores,fields=FIELDS,totals=totals,
        tests=tests,entity=entity,sources=sources,python=sys.version.split()[0],numpy=np.__version__)
    r.dump(out/'audit.json',report)
    print('audit',report['passed'],{a:totals[a]['joint_choose'] for a in r.ARMS},flush=True)
