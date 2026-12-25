"""Replay choices without the training code. Check all state snapshots and paired gates."""
import hashlib, math, sys
import run1187 as r
import numpy as np
from individual import CORE, Backbone, public_seed, world, course, Reader

FIELDS='checks verified_true paused paused_true missed wrong kept_correct false_write brier cost fast_weight'.split()
WINDOWS={'all':(0,16),'late':(8,16),'recovery':(11,16),'long_end':(10,16)}


def inspect(rows,policy,trace,models,selected=None):
    action,schedule=policy.split('_')
    name='dual' if action in ('pause','keep') else action
    base=name if name in ('local','time') else 'full'
    a,b,c,d,e,f,u,v,g,k=models[base]['weights']
    state=[0.]*4
    hist=[[] for _ in state]
    short=long=recent=0.
    states=[];entries=[]
    for t,((pair,tie,truth),(j,pause,y,p0,p1,weight)) in enumerate(zip(rows,trace,strict=True)):
        prob=[];mix=[];forecast=[]
        for src in pair:
            fast=1/(1+math.exp(-u*state[src]-v))
            n=len(hist[src])
            slow=(1+sum(hist[src]))/(2+n)
            if name in ('local','time'):alpha=None
            elif name=='full':alpha=1.
            elif name=='slow':alpha=0.
            elif name=='hard':alpha=float(short>=0.)
            else:
                features=[1.,fast-slow,abs(slow-fast),abs(fast-.5),abs(.5-slow),n/(2+n),short,long,recent]
                params=models[name]['weights']
                assert len(params)=={'dual':9,'constant':1,'static':6}[name]
                alpha=1/(1+math.exp(-sum(params[i]*features[i] for i in range(len(params)))))
            mix.append(alpha)
            prob.append(fast if alpha is None else alpha*fast+(1-alpha)*slow)
            forecast.append((fast,slow))
        assert abs(p0-prob[0])+abs(p1-prob[1])<1e-11
        preferred=tie
        if schedule=='replay':preferred=selected[t]
        elif schedule=='choose' and min(prob)<.25 and prob[0]!=prob[1]:preferred=int(prob[1]>prob[0])
        assert j==preferred and y==truth[j]
        x=1-j
        assert weight==mix[x]
        assert pause==int(action=='pause' or (action!='keep' and prob[x]>.25))
        missed=truth[x]
        wrong=(1-pause)*missed
        entries.append([1,y,pause,pause*missed,missed,wrong,1-wrong-pause,0,(missed-prob[x])**2,wrong+.25*pause,weight or 0.])
        src=pair[j]
        fast,slow=forecast[j]
        recent=(slow-y)**2-(fast-y)**2
        short=.4*short+.6*recent
        long=.85*long+.15*recent
        err=(fast-y)**2-.25
        hist[src].append(y)
        for i,value in enumerate(state):
            if i==src:state[i]=math.tanh(a*value+b*(2*y-1)+c)
            elif base!='local':state[i]=math.tanh((d+g*err)*value+(e+k*err)*(2*y-1)+f)
        if name=='dual':
            states.append(state+[float(sum(z)) for z in hist]+[float(len(z)) for z in hist]+[short,long,recent])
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
    trace=log['traces']['dual_choose']
    totals,states,_=inspect(log['rows'],'dual_choose',trace,weights)
    report={}
    for mode in ('bitmap','table'):
        r.guard(out)
        real=ref['traces'][mode]
        frames=real['frames']
        assert [f['name'] for f in frames]==['birth','rules','teach']+['receipt']*10+['waiting']+['receipt']*6+['settle','continue']
        restore=restart['traces'][mode]
        assert frames[13]['snapshot']==saved['data'][mode]
        assert frames[14:]==restore['frames'] and real['no_log_unmasked']==restore['no_log_unmasked']
        pending=[]
        outstanding=[]
        expected=[-1]*39
        h=[0.]*15
        last=None
        retention=[]
        norm=0.
        edits=[]
        for n,frame in enumerate(frames):
            snap=frame['snapshot']; data=snap['body']
            assert r.digest(data)==snap['sha256'] and data['model']==r.digest([weights[m]['weights'] for m in ('full','dual')])
            reader=Reader.restore(data['reader'],mode,seed,b)
            model=reader.person
            name=frame['name']; t=data['step']; act=frame['action']
            assert (t==-1 if n<3 else t==n-3 if n<13 else t==10 if n==13 else t==n-4)
            allowed=[]
            if name=='teach':
                assert act['ok']
                expected[:36]=old[:36]
                allowed=keys[:36]
            if name in ('waiting','receipt'):
                j,pause,y,p0,p1,_=trace[t]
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
    models=fit['models']
    prior=r.load(r.PREV/'results/fit.json.gz')['models']
    for name in ('full','local','time'):
        assert models[name]['weights']==prior[name]['weights']
    assert fit['pilot']==pilot and len(fit['observations'])==(48 if pilot else 768)
    for i,row in enumerate(fit['observations']):
        assert row==[[pair[tie],truth[tie]] for pair,tie,truth in r.scene(250000+i,'train')]
    data=r.training(fit['observations'],models)
    for name,n in r.SIZES.items():
        x=models[name]
        assert len(x['weights'])==n and len(x['loss'])==201 and x['gradient_error']<1e-7
        assert abs(r.gradient(np.array(x['weights']),data)[0]-x['loss'][-1])<1e-10
    log=r.load(out/'events.json.gz')
    seeds=[250999] if pilot else list(range(251000,251128))
    assert list(map(int,log))==seeds
    scores={a:{p:[] for p in r.POLICIES} for a in r.ARMS}
    steps={a:{p:np.zeros((16,len(FIELDS))) for p in r.POLICIES} for a in r.ARMS}
    for seed in seeds:
        r.guard(out)
        dataset=log[str(seed)]
        for arm in r.ARMS:
            rows=dataset[arm]['rows']; traces=dataset[arm]['traces']
            assert rows==r.scene(seed,arm) and len(rows)==16
            assert [x[:2] for x in rows]==[x[:2] for x in dataset['stable']['rows']]
            prefix={'flat':0,'long':5,'stable':16,'swap':8,'partial':8,'return':8}[arm]
            assert rows[:prefix]==dataset['stable']['rows'][:prefix]
            if arm=='return':
                assert rows[:11]==dataset['swap']['rows'][:11] and rows[11:]==dataset['stable']['rows'][11:]
            if arm=='long':
                assert rows[8:10]==dataset['swap']['rows'][8:10] and rows[10:]==dataset['stable']['rows'][10:]
            selected=[x[0] for x in traces['dual_choose']]
            assert traces['dual_choose']==traces['dual_replay']
            for policy in r.POLICIES:
                trace=traces[policy]
                assert trace[:prefix]==dataset['stable']['traces'][policy][:prefix]
                if arm=='return':assert trace[:11]==dataset['swap']['traces'][policy][:11]
                result,_,entries=inspect(rows,policy,trace,models,selected)
                assert len(entries)==16
                steps[arm][policy]+=entries
                scores[arm][policy].append([sum(x[9] for x in entries[i:j]) for i,j in WINDOWS.values()])
                if policy=='dual_choose':
                    flipped=[]
                    for (pair,tie,truth),action in zip(rows,trace):
                        other=truth.copy();other[1-action[0]]^=1
                        flipped.append([pair,tie,other])
                    assert r.episode(flipped,policy,models)==trace
    entity=verify_entity(out,seeds[0],log[str(seeds[0])]['return'],models)
    del log
    indices=np.random.default_rng(1187).integers(0,len(seeds),(5000,len(seeds)))
    totals={};tests={};fail=[];mechanism=[]
    for arm,by in scores.items():
        totals[arm]={};tests[arm]={}
        for policy,items in by.items():
            r.guard(out)
            z=steps[arm][policy]
            totals[arm][policy]=dict(zip(FIELDS,z.sum(0).tolist()))
            steps[arm][policy]=z.tolist()
            tests[arm][policy]={}
            reference='dual_fixed' if policy.endswith('_fixed') else 'dual_choose'
            diff=np.array(by[reference])-np.array(items)
            for col,(window,(start,end)) in enumerate(WINDOWS.items()):
                values=diff[:,col]
                ci=np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist()
                tests[arm][policy][window]=dict(delta=float(values.sum()),mean=float(values.mean()),ci=ci,
                    total=float(z[start:end,9].sum()),wins=int((values<0).sum()),ties=int((values==0).sum()),
                    weight=None if policy.split('_')[0] in ('local','time','pause','keep') else float(z[start:end,10].sum()/(len(seeds)*(end-start))))
    gates=[('stable','full_choose','all','ci',0),('return','full_choose','recovery','ci',0),
           ('swap','full_choose','late','limit',.1),('swap','pause_replay','all','ci',0),
           ('partial','full_choose','all','mean',0),('long','full_choose','long_end','mean',0)]
    for arm,policy,window,key,limit in gates:
        t=tests[arm][policy][window]
        if (t['mean']>limit if key=='mean' else t['ci'][1]>limit if key=='limit' else t['ci'][1]>=limit):
            fail.append([arm,policy,window])
    for m in ('constant_replay','static_replay'):
        if tests['return'][m]['recovery']['ci'][1]>=0:mechanism.append(m)
    paths=[r.HERE/f for f in ('PLAN.md','run1187.py','individual.py','audit.py')]
    paths+=[r.HERE.parent/'occupancy_1184/reader.py',r.PREV/'run1186.py',r.PREV/'results/fit.json.gz',r.HERE.parent/'suspension_1185/run1185.py']
    paths+=[CORE/f for f in ('journey.py','person.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    sources={p.relative_to(r.ROOT).as_posix().removeprefix('github_core/'):hashlib.sha256(
        p.read_bytes() if p.suffix=='.gz' else p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths}
    report=dict(pilot=pilot,passed=not (fail or pilot),mechanism_passed=not (mechanism or pilot),
        gates=gates,failed=fail,mechanism_failed=mechanism,scores=scores,windows=WINDOWS,fields=FIELDS,steps=steps,
        totals=totals,tests=tests,entity=entity,sources=sources,python=sys.version.split()[0],numpy=np.__version__)
    r.dump(out/'audit.json',report)
    print('audit',report['passed'],report['mechanism_passed'],fail,mechanism,
          {a:totals[a]['dual_choose']['cost'] for a in r.ARMS},flush=True)
