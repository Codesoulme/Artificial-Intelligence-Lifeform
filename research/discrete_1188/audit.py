"""Reconstruct the readouts and all action costs from receipt histories."""
import hashlib, math, random
import run1188 as r
import numpy as np
from individual import CORE, Backbone, public_seed, world, course, Reader

FIELDS = 'checks verified_true paused paused_true missed wrong kept_correct false_write cost improved harmed'.split()
WINDOWS = {'all':(0,16),'late':(8,16),'recovery':(11,16),'long_end':(10,16)}


def readout(log, src, fast, slow, errors):
    f, b = 2*fast-1, 2*slow-1
    n = sum(i == src for i,_ in log)
    x = [1.,f,b,abs(f),abs(b),abs(f-b),n/(n+2),*errors,*[(f-b)*d for d in errors]]
    for k in (2,4,6):
        def votes(rows):
            vals = [[y for i,y in rows if i==s] for s in range(4)]
            return [(2*sum(v)-len(v))/(len(v)+1) for v in vals]
        a, z = votes(log[-k:]), votes(log[:-k])
        other = [i for i in range(4) if i!=src]
        agree = sum(a[i]*z[i] for i in other)
        x += [a[src],z[src],sum(a[i] for i in other),sum(z[i] for i in other),
              a[src]*agree,z[src]*agree,f*agree]
    return x


def inspect(rows,schedule,trace,models,training=False):
    a,b,c,d,e,f,u,v,g,k = models['full']['weights']
    state, log, states, records = [0.]*4, [], [], []
    short = long = recent = 0.
    for (pair,tie,truth), row in zip(rows,trace,strict=True):
        p, fast, slow = [], [], []
        for s in pair:
            F = 1/(1+math.exp(-u*state[s]-v))
            values = [y for i,y in log if i==s]
            n = len(values)
            B = (1+sum(values))/(2+n)
            x = [1.,F-B,abs(F-B),abs(F-.5),abs(B-.5),n/(2+n),short,long,recent]
            alpha = 1/(1+math.exp(-sum(w*t for w,t in zip(models['dual']['weights'],x,strict=True))))
            p.append(alpha*F+(1-alpha)*B)
            fast.append(F)
            slow.append(B)
        preferred = tie if min(p)>=.25 or p[0]==p[1] else int(p[1]>p[0])
        if training:
            pair0, tie0, j, y, match = row
            assert pair0==pair and tie0==tie and match==int(preferred!=j)
            feats = readout(log,pair[j],fast[j],slow[j],[short,long,recent])
            records.append([y,match,*feats])
        else:
            j,y,prob,z,base,actions = row
            assert prob==p and j==(preferred if schedule=='choose' else tie)
            q = 1-j
            F, B = fast[q], slow[q]
            feats = readout(log,pair[q],F,B,[short,long,recent])
            logits = [sum(w*t for w,t in zip(models[m]['weights'],feats[:n],strict=True))
                      for m,n in r.SIZES.items()]
            mix = 1/(1+math.exp(-models['constant']['weights'][0]))
            assert logits==z and base==[p[q],mix*F+(1-mix)*B,F,B,F if short>=0 else B]
            assert actions==[int(l>0) for l in z]+[int(h>.25) for h in base]+[1,0]
            missed = truth[q]
            old_cost = .25 if p[q]>.25 else missed
            def metrics(stop):
                wrong = missed*(1-stop)
                cost = wrong+.25*stop
                return [1,y,stop,stop*missed,missed,wrong,1-stop-wrong,0,cost,
                        int(cost<old_cost),int(cost>old_cost)]
            records.append([metrics(stop) for stop in actions])
        assert y==truth[j]
        src = pair[j]
        recent = (slow[j]-y)**2-(fast[j]-y)**2
        short, long = .4*short+.6*recent, .85*long+.15*recent
        err = (fast[j]-y)**2-.25
        log.append([src,y])
        for i,value in enumerate(state):
            if i==src:
                state[i] = math.tanh(a*value+b*(2*y-1)+c)
            else:
                state[i] = math.tanh((d+g*err)*value+(e+k*err)*(2*y-1)+f)
        hist = [[y for i,y in log if i==s] for s in range(4)]
        states.append(state+[float(sum(z)) for z in hist]+[float(len(z)) for z in hist]+[short,long,recent,log[-6:]])
    return np.array(records),states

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
    trace=log['traces']['choose']
    records,states=inspect(log['rows'],'choose',trace,weights)
    totals=records[:,0].sum(0).tolist()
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
        h=r.initial()
        last=None
        retention=[]
        norm=0.
        edits=[]
        for n,frame in enumerate(frames):
            snap=frame['snapshot']; data=snap['body']
            assert r.digest(data)==snap['sha256'] and data['model']==r.digest([weights[m]['weights'] for m in ('full','dual','direct')])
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
                j,y,prob,scores,_,actions=trace[t]
                pause=actions[0]
                i=2*t+j
                req=dict(pair=log['rows'][t][0],claims=claims[2*t:2*t+2],j=j,p=prob,score=scores[0],pause=bool(pause))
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



def training(out, pilot, fit):
    models = fit['models']
    prior = r.load(r.PREV/'results/fit.json.gz')['models']
    for m in ('full','dual','constant'):
        assert models[m]['weights']==prior[m]['weights']
    assert fit['pilot']==pilot and len(fit['observations'])==(48 if pilot else 768)
    records = []
    for i,row in enumerate(fit['observations']):
        if i%16==0:
            r.guard(out)
        seed = 252000+i
        rng = random.Random(seed+8000000)
        assert [v[2] for v in row]==[rng.randrange(2) for _ in range(16)]
        records.extend(inspect(r.scene(seed,'train'),'fixed',row,models,True)[0])
    x = np.array(records)
    assert np.array_equal(x,r.design(fit['observations'],models))
    assert fit['matched']==x[:,1].sum()
    for m,n in r.SIZES.items():
        info = models[m]
        w = np.array(info['weights'])
        assert len(w)==n and len(info['loss'])==11 and info['gradient_error']<1e-7
        y = x[:,0]
        weight = np.where(y==1,.75,.25)*(2*x[:,1] if m=='matched' else 1)
        z = x[:,2:2+n]@w
        loss = np.mean(weight*(np.logaddexp(0,z)-y*z))+.00005*sum(w*w)
        assert abs(info['loss'][-1]-loss)<1e-11
        assert max(abs(r.objective(w,x,m=='matched')[1]))<1e-7
    return dict(n=len(x),matched=fit['matched'],true=int(sum(x[:,0])),
                matched_true=int(x[:,0]@x[:,1]))


def run(out,pilot):
    fit = r.load(out/'fit.json.gz')
    models = fit['models']
    coverage = training(out,pilot,fit)
    del fit
    log = r.load(out/'events.json.gz')
    seeds = [252999] if pilot else list(range(253000,253128))
    assert list(map(int,log))==seeds
    indices = np.random.default_rng(1188).integers(0,len(seeds),(5000,len(seeds)))
    tests, totals, scores, boundary, steps = {}, {}, {}, {}, {}
    for arm in r.ARMS:
        prefix = {'flat':0,'long':5,'stable':16,'swap':8,'partial':8,'return':8}[arm]
        cut = 10 if arm=='long' else 11
        for schedule in r.SCHEDULES:
            key = arm+'_'+schedule
            batch, masks = [], []
            for seed in seeds:
                r.guard(out)
                dataset = log[str(seed)]
                rows = dataset[arm]['rows']
                trace = dataset[arm]['traces'][schedule]
                stable = dataset['stable']
                assert rows==r.scene(seed,arm) and len(trace)==len(rows)==16
                assert [x[:2] for x in rows]==[x[:2] for x in stable['rows']]
                assert rows[:prefix]==stable['rows'][:prefix]
                assert trace[:prefix]==stable['traces'][schedule][:prefix]
                if arm=='return':
                    assert rows[:11]==dataset['swap']['rows'][:11] and rows[11:]==stable['rows'][11:]
                    assert trace[:11]==dataset['swap']['traces'][schedule][:11]
                if arm=='long':
                    assert rows[8:10]==dataset['swap']['rows'][8:10] and rows[10:]==stable['rows'][10:]
                entries,_ = inspect(rows,schedule,trace,models)
                batch.append(entries)
                masks.append([t>=cut and x[4][3]==.25 and x[4][2]>.25 for t,x in enumerate(trace)])
                flipped=[]
                for (pair,tie,truth),action in zip(rows,trace):
                    other=truth.copy()
                    other[1-action[0]] ^= 1
                    flipped.append([pair,tie,other])
                assert r.episode(flipped,schedule,models)==trace
            arr = np.array(batch)
            mask = np.array(masks)
            tests[key],totals[key],scores[key],boundary[key],steps[key] = {},{},{},{},{}
            for i,m in enumerate(r.METHODS):
                r.guard(out)
                z = arr[:,:,i,:]
                steps[key][m] = z.sum(0).tolist()
                totals[key][m] = dict(zip(FIELDS,z.sum((0,1)).tolist()))
                boundary[key][m] = dict(zip(FIELDS,z[mask].sum(0).tolist()))
                tests[key][m] = {}
                scores[key][m] = z[:,:,8].tolist()
                for window,(start,end) in WINDOWS.items():
                    delta = (arr[:,start:end,0,8]-z[:,start:end,8]).sum(1)
                    ci = np.quantile(delta[indices].mean(1),[.025,.975]).tolist()
                    tests[key][m][window] = dict(delta=float(delta.sum()),mean=float(delta.mean()),ci=ci,
                        total=float(z[:,start:end,8].sum()),wins=int((delta<0).sum()),ties=int((delta==0).sum()))
    entity = verify_entity(out,seeds[0],log[str(seeds[0])]['return'],models)
    main = [('return','dual','recovery','better'),('stable','dual','all','limit'),('swap','dual','late','limit'),
            ('partial','dual','all','mean'),('long','dual','long_end','mean'),('swap','pause','all','better')]
    mechanism = [('return','short','recovery','better'),('return','dual','edge','negative'),('swap','dual','edge','nonpositive')]
    def passes(gate):
        arm,m,w,rule = gate
        key = arm+'_choose'
        if w=='edge':
            delta = boundary[key]['direct']['cost']-boundary[key][m]['cost']
            return delta<0 if rule=='negative' else delta<=0
        t = tests[key][m][w]
        return {'mean':t['mean']<=0,'better':t['ci'][1]<0,'limit':t['ci'][1]<=.1}[rule]
    paths = [r.HERE/f for f in ('PLAN.md','run1188.py','individual.py','audit.py')]
    paths += [r.HERE.parent/'occupancy_1184/reader.py',r.PREV/'run1187.py',r.PREV/'results/fit.json.gz',
              r.HERE.parent/'surprise_1186/run1186.py',r.HERE.parent/'surprise_1186/results/fit.json.gz',
              r.HERE.parent/'suspension_1185/run1185.py']
    paths += [CORE/f for f in ('journey.py','person.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    sources = {p.relative_to(r.ROOT).as_posix().removeprefix('github_core/'):hashlib.sha256(
        p.read_bytes() if p.suffix=='.gz' else p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths}
    report = dict(pilot=pilot, passed=not pilot and all(map(passes,main)),
        mechanism_passed=not pilot and all(map(passes,mechanism)),gates=main,mechanism=mechanism,
        failed=[g for g in main+mechanism if not passes(g)],coverage=coverage,methods=r.METHODS,
        scores=scores,windows=WINDOWS,fields=FIELDS,steps=steps,totals=totals,boundary=boundary,
        tests=tests,entity=entity,sources=sources,python=r.sys.version.split()[0],numpy=np.__version__)
    r.dump(out/'audit.json',report)
    print('audit',report['passed'],report['mechanism_passed'],report['failed'],coverage,flush=True)
