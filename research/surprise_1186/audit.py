"""Scalar decision replay, state audits, paired estimates and gates. No fitting here."""
import hashlib, math, sys
import run1186 as r
import numpy as np
from individual import CORE, Backbone, public_seed, world, course, Reader

FIELDS='checks verified_true paused paused_true missed wrong kept_correct false_write brier cost'.split()


def inspect(rows,policy,trace,models,selected=None):
    variant,schedule=policy.split('_')
    name=variant if variant in r.MODELS else 'full'
    h=[0.]*4
    hist=[[] for _ in h]
    states=[]
    entries=[]
    for t,((pair,tie,truth),(j,pause,y,p0,p1)) in enumerate(zip(rows,trace,strict=True)):
        if name in r.TRAIN:
            a,b,c,d,e,f,u,v,g,k=models[name]['weights']
            if variant in ('noG','noGK'):g=0.
            if variant in ('noK','noGK'):k=0.
            p=[1/(1+math.exp(-u*h[idx]-v)) for idx in pair]
        elif name=='count':
            p=[(sum(hist[idx])+1)/(len(hist[idx])+2) for idx in pair]
        else:
            p=[sum(x*2**(-i-1) for i,x in enumerate(reversed(hist[idx])))+.5**(len(hist[idx])+1) for idx in pair]
        assert abs(p0-p[0])+abs(p1-p[1])<1e-12
        preferred=tie
        if schedule=='replay':preferred=selected[t]
        elif schedule=='choose' and min(p)<.25 and p[0]!=p[1]:preferred=int(p[1]>p[0])
        assert j==preferred and y==truth[j]
        x=1-j
        assert pause==int(variant=='pause' or (variant!='keep' and p[x]>.25))
        missed=truth[x]
        wrong=(1-pause)*missed
        entries.append([1,y,pause,pause*missed,missed,wrong,1-wrong-pause,0,(missed-p[x])**2,wrong+.25*pause])
        src=pair[j]
        hist[src].append(y)
        if name in r.TRAIN:
            error=(p[j]-y)**2-.25
            for idx in range(4):
                if idx==src:h[idx]=math.tanh(a*h[idx]+b*(2*y-1)+c)
                elif variant=='expected':
                    branches=[]
                    for label in (0,1):
                        q=(p[j]-label)**2-.25
                        branches.append(math.tanh((d+g*q)*h[idx]+(e+k*q)*(2*label-1)+f))
                    h[idx]=(1-p[j])*branches[0]+p[j]*branches[1]
                elif name!='local':
                    value=(d+error*g)*h[idx]+(e+error*k)*(2*y-1)+f
                    h[idx]=math.tanh(value)
            states.append(h.copy())
    return [sum(col) for col in zip(*entries)],states,entries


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
    trace=log['traces']['full_choose']
    totals,states,_=inspect(log['rows'],'full_choose',trace,weights)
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
            assert r.digest(data)==snap['sha256'] and data['model']==r.digest(weights['full']['weights'])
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


WINDOWS={'all':(0,16),'late':(8,16),'recovery':(11,16)}


def run(out,pilot):
    fit=r.load(out/'fit.json.gz')
    assert fit['pilot']==pilot
    models=fit['models']
    assert len(fit['observations'])==(32 if pilot else 512)
    for i,row in enumerate(fit['observations']):
        assert row==[[pair[tie],truth[tie]] for pair,tie,truth in r.scene(246000+i,'train')]
    for name,model in models.items():
        assert len(model['loss'])==101 and model['gradient_error']<1e-7
        w=model['weights']
        assert all(w[j]==0 for j in (4,8,9) if not r.mask(name)[j])
        assert abs(r.gradient(np.array(w),np.array(fit['observations']),name)[0]-model['loss'][-1])<1e-10
    log=r.load(out/'events.json.gz')
    seeds=[248999] if pilot else list(range(249000,249128))
    assert list(map(int,log))==seeds
    scores={a:{p:[] for p in r.POLICIES} for a in r.ARMS}
    steps={a:{p:np.zeros((16,len(FIELDS))) for p in r.POLICIES} for a in r.ARMS}
    influence={arm:dict(positive=0,negative=0,zero=0,reversals=0,checks=0) for arm in r.ARMS}
    for seed in seeds:
        r.guard(out)
        dataset=log[str(seed)]
        for arm in r.ARMS:
            rows=dataset[arm]['rows']; traces=dataset[arm]['traces']
            assert rows==r.scene(seed,arm) and len(rows)==16
            assert [x[:2] for x in rows]==[x[:2] for x in dataset['stable']['rows']]
            if arm not in ('flat','stable'):assert rows[:8]==dataset['stable']['rows'][:8]
            if arm=='return':
                assert rows[:11]==dataset['swap']['rows'][:11] and rows[11:]==dataset['stable']['rows'][11:]
            selected=[x[0] for x in traces['full_choose']]
            assert traces['full_choose']==traces['full_replay']
            for policy in r.POLICIES:
                trace=traces[policy]
                if arm not in ('flat','stable'):assert trace[:8]==dataset['stable']['traces'][policy][:8]
                if arm=='return':assert trace[:11]==dataset['swap']['traces'][policy][:11]
                result,states,entries=inspect(rows,policy,trace,models,selected)
                assert len(entries)==16
                steps[arm][policy]+=entries
                scores[arm][policy].append([sum(x[-1] for x in entries[i:j]) for i,j in WINDOWS.values()])
                if policy=='full_choose':
                    stats=influence[arm]
                    a,b,c,d,e,f,u,v,g,k=models['full']['weights']
                    for t,(pair,tie,truth) in enumerate(rows):
                        j=selected[t]
                        src=pair[j]
                        before=states[t-1] if t else [0.]*4
                        p=trace[t][3+j]
                        dev=p-.5
                        for idx,h in enumerate(before):
                            if idx==src:continue
                            center=(d+g*dev**2)*h+f-k*dev
                            swing=e-g*dev*h+k*dev**2
                            stats['positive' if swing>0 else 'negative' if swing<0 else 'zero']+=1
                            stats['checks']+=1
                            stats['reversals']+=int(swing*e<0)
                            for label in (0,1):
                                x=2*label-1
                                q=(p-label)**2-.25
                                z=(d+g*q)*h+(e+k*q)*x+f
                                assert abs(z-center-x*swing)<1e-12
                    flipped=[]
                    for (pair,tie,truth),action in zip(rows,trace):
                        other=truth.copy();other[1-action[0]]^=1
                        flipped.append([pair,tie,other])
                    assert r.episode(flipped,policy,models)==trace
    entity=verify_entity(out,seeds[0],log[str(seeds[0])]['swap'],models)
    del log
    indices=np.random.default_rng(1186).integers(0,len(seeds),(5000,len(seeds)))
    totals={};tests={};fail=[];mechanism=[]
    for arm,by in scores.items():
        totals[arm]={};tests[arm]={}
        for policy,items in by.items():
            r.guard(out)
            z=steps[arm][policy]
            totals[arm][policy]=dict(zip(FIELDS,z.sum(0).tolist()))
            steps[arm][policy]=z.tolist()
            tests[arm][policy]={}
            reference='full_fixed' if policy.endswith('_fixed') else 'full_choose'
            diff=np.array(by[reference])-np.array(items)
            for col,(window,(start,end)) in enumerate(WINDOWS.items()):
                values=diff[:,col]
                ci=np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist()
                tests[arm][policy][window]=dict(delta=float(values.sum()),mean=float(values.mean()),ci=ci,
                    total=float(z[start:end,-1].sum()),wins=int((values<0).sum()),ties=int((values==0).sum()))
            test=tests[arm][policy]
            if arm in ('stable','swap'):
                if policy in ('joint_choose','time_choose','local_choose','exp_choose','pause_replay') and test['all']['ci'][1]>=0:
                    fail.append([arm,policy,'interval'])
                control='time_replay' if arm=='swap' else 'local_replay'
                if policy in (control,'noGK_replay') and test['late']['ci'][1]>=0:
                    mechanism.append([arm,policy,'late_interval'])
            if arm in ('partial','return') and policy=='joint_choose' and test['all']['delta']>0:
                fail.append([arm,policy,'increase'])
    paths=[r.HERE/f for f in ('PLAN.md','run1186.py','individual.py','audit.py')]
    paths+=[r.HERE.parent/'occupancy_1184/reader.py',r.PREV/'run1185.py',r.PREV/'results/fit.json.gz']
    paths+=[CORE/f for f in ('journey.py','person.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    sources={p.relative_to(r.ROOT).as_posix().removeprefix('github_core/'):hashlib.sha256(
        p.read_bytes() if p.suffix=='.gz' else p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths}
    report=dict(pilot=pilot,passed=not (fail or pilot),mechanism_passed=not (mechanism or pilot),
        influence=influence,failed=fail,mechanism_failed=mechanism,scores=scores,windows=WINDOWS,fields=FIELDS,steps=steps,
        totals=totals,tests=tests,entity=entity,sources=sources,python=sys.version.split()[0],numpy=np.__version__)
    r.dump(out/'audit.json',report)
    print('audit',report['passed'],report['mechanism_passed'],fail,mechanism,
          {a:totals[a]['full_choose']['cost'] for a in r.ARMS},flush=True)
