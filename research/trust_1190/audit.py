"""Independent scalar checks of probabilities, timing, receipts, costs and real snapshots."""
import math, hashlib
import run1190 as r
import numpy as np
from individual import CORE, Backbone, public_seed, world, course, Reader

FIELDS = 'checks verified_true paused paused_true missed wrong kept_correct false_write wait changed saved harmed raw cents'.split()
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



def scalar(x,y,w):
    def dot(v,w):
        return math.fsum(a*b for a,b in zip(v,w,strict=True))
    def sigmoid(z):
        return 1/(1+math.exp(-z))

    a,b=dot(x,w[:34]),dot(y,w[:34])
    c=w[34]+x[1]*y[1]*w[35]+x[2]*y[2]*w[36]+(x[2]*y[1]+y[2]*x[1])*w[37]
    c+=w[38]*(x[6]+y[6])+w[39]*x[6]*y[6]+w[40]*abs(x[1]-y[1])+w[41]*abs(x[2]-y[2])
    c+=dot(w[42:45],x[7:10])
    for j in range(3):
        i=13+j*7
        u,v,t=w[45+3*j:48+3*j]
        c+=u*x[i]*y[i]+v*x[i+1]*y[i+1]+t*(x[i]*y[i+1]+x[i+1]*y[i])
    asked=sigmoid(2*a+math.log(math.cosh(b+c)/math.cosh(b-c)))
    conditional=[sigmoid(2*(b-c)),sigmoid(2*(b+c))]
    prior=(1-asked)*conditional[0]+asked*conditional[1]
    gain=sum(p*(min(.25,prior)-min(.25,z)) for p,z in zip((1-asked,asked),conditional))
    return asked,prior,conditional,gain


def inspect(rows,schedule,trace,models,delayed=False):
    state=[0.]*4
    hist=[[] for _ in range(4)]
    log,states,records=[],[],[]
    errors=[0.]*3
    memory=[0.]*6
    a,b,c,d,e,f,u,v,g,k=models['full']['weights']
    def forecasts(s):
        fast=1/(1+math.exp(-u*state[s]-v))
        n=len(hist[s])
        slow=(1+sum(hist[s]))/(2+n)
        features=[1.,fast-slow,abs(fast-slow),abs(fast-.5),abs(slow-.5),n/(2+n),*errors]
        alpha=1/(1+math.exp(-sum(p*q for p,q in zip(models['dual']['weights'],features,strict=True))))
        return fast,slow,alpha*fast+(1-alpha)*slow
    for t,((pair,tie,truth),(q,y,pauses,waits)) in enumerate(zip(rows,trace,strict=True)):
        probs=[forecasts(i) for i in pair]
        p=[z[2] for z in probs]
        j=tie if schedule=='fixed' or min(p)>=.25 or p[0]==p[1] else int(p[1]>p[0])
        assert q['j']==j and q['pair']==pair and p==q['p'] and truth[j]==y
        x,z=[readout(log,pair[i],*probs[i][:2],errors) for i in (j,1-j)]
        asked,prior,cond,gain=scalar(x,z,models['joint']['weights'])
        ra,rp,rc,rg=scalar(x,z,models['refit']['weights'])
        direct=math.fsum(w*y0 for w,y0 in zip(models['direct']['weights'],z,strict=True))
        default=direct>0
        diff=cond[1]-cond[0]
        change=asked if (cond[1]>.25)!=default else 1-asked
        feats=[1.,x[1],x[2],z[1],z[2],x[6],z[6],asked,prior,diff,abs(diff),10*gain,
               math.tanh(direct),change,abs(z[1]-z[2]),abs(x[1]-x[2])]
        feats+=memory+[diff*w for w in memory]+[change*w for w in memory]+[math.tanh(direct)*w for w in memory]
        scores=[math.fsum(w[i]*feats[i] for i in range(n)) for w,n in [
            (models['trust']['weights'],40),(models['omit']['weights'],16),
            (models['trust']['weights'],16),(models['constant']['weights'],1)]]
        expected=[asked,prior,*cond,gain,ra,rp,*rc,rg,direct,*scores]
        actual=[q['asked'],q['prior'],*q['conditional'],q['gain'],q['refit'][0],q['refit'][1],
                *q['refit'][2],q['refit'][3],q['direct'],q['score'],*q['alt']]
        assert max(abs(x0-y0) for x0,y0 in zip(expected,actual,strict=True))<1e-10
        price=3 if delayed else 1
        ok=(cond[1]>.25)!=(cond[0]>.25)
        flags=[ok and z0>price/100 for z0 in scores]+[rg>price/100,gain>price/100,False,False,ok,False]
        assert q['price']==price and q['eligible']==ok and q['wait']==flags[0] and flags==waits
        decisions=[cond[y]>.25 if w else default for w in flags[:4]]
        decisions.extend([(rc[y] if flags[4] else rp)>.25,(cond[y] if flags[5] else prior)>.25,
                          default,p[1-j]>.25,cond[y]>.25 if ok else default,True])
        assert decisions==pauses and len(pauses)==len(r.METHODS)
        missed=truth[1-j]
        def metrics(pause,wait):
            wrong=missed*(1-pause)
            raw=wrong*100+25*pause
            base=25 if default else 100*missed
            return [1,y,pause,missed*pause,missed,wrong,1-pause-wrong,0,wait,int(pause!=default),
                    int(raw<base),int(raw>base),raw,raw+price*wait]
        records.append([metrics(act,flag) for act,flag in zip(pauses,waits,strict=True)])
        if not delayed or t>0:
            req,ans=trace[t-int(delayed)][:2]
            s=req['pair'][req['j']]
            fast,slow,_=forecasts(s)
            last=next((int(ans!=label) for i,label in reversed(log[-6:]) if i==s),.5)
            vals=[(fast-ans)**2,(slow-ans)**2,last]
            memory=[(1-rate)*val+rate*vals[i%3] for i,(val,rate) in enumerate(zip(memory,[.6]*3+[.15]*3))]
            delta=vals[1]-vals[0]
            errors=[.4*errors[0]+.6*delta,.85*errors[1]+.15*delta,delta]
            err=vals[0]-.25
            for i,value in enumerate(state):
                if i==s:state[i]=math.tanh(a*value+b*(2*ans-1)+c)
                else:state[i]=math.tanh((d+g*err)*value+(e+k*err)*(2*ans-1)+f)
            hist[s].append(ans)
            log.append([s,ans])
        states.append(state+[float(sum(l)) for l in hist]+[float(len(l)) for l in hist]+errors+[log[-6:]]+memory)
    return np.array(records,dtype=np.int32),states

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
            assert r.digest(data)==snap['sha256'] and data['model']==r.digest([weights[m]['weights'] for m in r.DEPLOY])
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
                q,y,actions,_=trace[t]
                j=q['j']
                pause=actions[0]
                i=2*t+j
                req={k:v for k,v in q.items() if k not in ('alt','refit')}
                req['claims']=claims[2*t:2*t+2]
                if name=='waiting':
                    assert req==data['request'] and act is None
                else:
                    assert act==dict(request=req,y=y,ok=bool(y),pause=bool(pause))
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
            unmasked=unmasked,pending=rejected,waits=totals[8],cost=totals[13]/100,checks=16,settlement_checks=16,continued=2,
            final_correct=38,untaught=expected[-1],peak=norm,edits=edits,
            personal=mat.nbytes+gate.nbytes+(12 if mode=='bitmap' else 0),
            snapshot=len(r.encode(saved['data'][mode])))
    assert all(x['shown']==y['shown'] and x['rules']==y['rules'] for x,y in zip(
        ref['traces']['bitmap']['frames'],ref['traces']['table']['frames'],strict=True))
    return dict(shared=ref['shared'],modes=report)





def training(fit,pilot):
    models=fit['models']
    prior=r.load(r.PREV/'results/fit.json.gz')['models']
    for m in r.DEPLOY[:-1]:assert models[m]['weights']==prior[m]['weights']
    assert fit['pilot']==pilot and len(fit['observations'])==(50 if pilot else 800)
    for i,obs in enumerate(fit['observations']):
        assert obs==[[pair[j],truth[j]] for pair,j,truth in r.scene(256000+i,'train')]
    pairs,data=r.training(fit['observations'],models)
    assert len(pairs)==fit['pairs'] and len(data)==fit['eligible']==sum(fit['outcomes'].values())
    for m,n in r.SIZES.items():
        w=np.array(models[m]['weights'])
        x,y=data[:,1:n+1],data[:,0]
        theta=np.linalg.lstsq(np.vstack([x,np.eye(n)*math.sqrt(.002*len(y))]),np.r_[y,np.zeros(n)],rcond=None)[0]
        assert max(abs(theta-w))<1e-9
    loss,g=r.old.objective(np.array(models['refit']['weights']),r.old.design(pairs,'joint'))
    assert max(abs(g))<1e-7 and abs(loss-models['refit']['loss'][-1])<1e-9


def check_schedule(out,pilot,schedule,log,models,seeds):
    ix=np.random.default_rng(1190).integers(0,len(seeds),(5000,len(seeds)))
    totals,tests,steps,scores={},{},{},{}
    def paired(x,y):
        d=x-y
        ci=np.quantile(d[ix].mean(1)/100,[.025,.975]).tolist()
        return dict(delta=int(d.sum())/100,mean=float(d.mean()/100),ci=ci,total=int(y.sum())/100,
                    wins=int((d<0).sum()),ties=int((d==0).sum()))
    for arm in r.ARMS:
        prefix={'flat':0,'independent':0,'long':5,'stable':16,'swap':8,'partial':8,'return':8,
                'single':0,'double':5,'delay':0}[arm]
        key=arm+'_'+schedule
        batch=[]
        for i,seed in enumerate(seeds):
            if i%8==0:r.guard(out)
            data=log[str(seed)]
            rows=data[arm]['rows']
            trace=data[arm]['traces'][schedule]
            stable=data['stable']
            assert rows==r.scene(seed,arm) and len(trace)==len(rows)==16
            assert [x[:2] for x in rows]==[x[:2] for x in stable['rows']]
            assert rows[:prefix]==stable['rows'][:prefix] and trace[:prefix]==stable['traces'][schedule][:prefix]
            if arm=='return':
                assert rows[:11]==data['swap']['rows'][:11] and rows[11:]==stable['rows'][11:]
                assert trace[:11]==data['swap']['traces'][schedule][:11]
            if arm=='double':assert rows[11:]==stable['rows'][11:] and rows[8:11]==data['swap']['rows'][8:11]
            if arm=='delay':assert rows==data['return']['rows']
            entries,states=inspect(rows,schedule,trace,models,arm=='delay')
            batch.append(entries)
            flipped=[]
            for (pair,tie,truth),(q,y,acts,waits) in zip(rows,trace):
                values=truth.copy()
                values[1-q['j']]^=1
                flipped.append([pair,tie,values])
            assert r.episode(flipped,schedule,models,arm=='delay')==trace
            if arm=='delay':
                # Run actual queue with a changed in-flight reply, rotating the probe across worlds.
                t=i%15
                changed=[[pair,tie,y.copy()] for pair,tie,y in rows[:t+2]]
                changed[t][2][trace[t][0]['j']]^=1
                replay=r.episode(changed,schedule,models,True)
                assert replay[t][1]!=trace[t][1] and replay[t+1][0]==trace[t+1][0]
        arr=np.array(batch)
        tests[key],totals[key],scores[key],steps[key]={},{},{},{}
        for i,m in enumerate(r.METHODS):
            r.guard(out)
            z=arr[:,:,i,:]
            steps[key][m]=z.sum(0).tolist()
            totals[key][m]=dict(zip(FIELDS,z.sum((0,1)).tolist()))
            scores[key][m]=z[:,:,13].tolist()
            tests[key][m]={}
            for w,(a,b) in WINDOWS.items():
                tests[key][m][w]=dict(paired(arr[:,a:b,0,13].sum(1),z[:,a:b,13].sum(1)),
                    raw=int(z[:,a:b,12].sum())/100,waits=int(z[:,a:b,8].sum()))
    def combined(m):
        return sum(np.array(scores[a+'_'+schedule][m]).sum(1) for a in ('stable','partial','independent','return','swap'))
    joint={m:paired(combined('trust'),combined(m)) for m in r.METHODS}
    return dict(tests=tests,totals=totals,steps=steps,scores=scores,combined=joint)


def run(out,pilot,fixed=False):
    fit=r.load(out/'fit.json.gz')
    models=fit['models']
    if fixed:training(fit,pilot)
    log=r.load(out/'events.json.gz')
    seeds=[256999] if pilot else list(range(257000,257128))
    assert list(map(int,log))==seeds and fit['pilot']==pilot
    fingerprint=r.digest([models,seeds])
    if fixed:
        report=check_schedule(out,pilot,'fixed',log,models,seeds)
        r.dump(out/'fixed.json',dict(report,fingerprint=fingerprint))
        print('fixed and training checked',flush=True)
        return
    report=check_schedule(out,pilot,'choose',log,models,seeds)
    baseline=r.load(out/'fixed.json')
    assert baseline['fingerprint']==fingerprint
    for k in ('steps','scores','tests','totals'):report[k].update(baseline[k])
    entity=verify_entity(out,seeds[0],log[str(seeds[0])]['return'],models)
    main=[(a,'direct','all','limit') for a in ('stable','partial','independent')]
    main+=[('return','direct','recovery','better'),('swap','direct','late','better'),('long','direct','long_end','mean'),
           ('single','direct','all','mean'),('double','direct','all','mean'),('delay','direct','recovery','limit')]
    mechanism=[('combined',m,'all','better') for m in ('omit','refit')]+[('return','constant','recovery','sum')]
    def passes(gate):
        a,m,w,rule=gate
        t=report['combined'][m] if a=='combined' else report['tests'][a+'_choose'][m][w]
        return {'mean':t['mean']<=0,'better':t['ci'][1]<0,'limit':t['ci'][1]<=.1,'sum':t['delta']<0}[rule]
    paths=[r.HERE/f for f in ('PLAN.md','run1190.py','individual.py','audit.py')]
    paths+=[r.HERE.parent/f for f in ('occupancy_1184/reader.py','suspension_1185/run1185.py',
        'surprise_1186/run1186.py','surprise_1186/results/fit.json.gz','dual_1187/run1187.py',
        'dual_1187/results/fit.json.gz','discrete_1188/run1188.py','discrete_1188/results/fit.json.gz',
        'paired_1189/run1189.py','paired_1189/results/fit.json.gz')]
    paths+=[CORE/f for f in ('journey.py','person.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    sources={p.relative_to(r.ROOT).as_posix().removeprefix('github_core/'):hashlib.sha256(
        p.read_bytes() if p.suffix=='.gz' else p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths}
    report.update(pilot=pilot,passed=not pilot and all(map(passes,main)),mechanism_passed=not pilot and all(map(passes,mechanism)),
        gates=main,mechanism=mechanism,failed=[g for g in main+mechanism if not passes(g)],methods=r.METHODS,
        windows=WINDOWS,fields=FIELDS,entity=entity,sources=sources,python=r.sys.version.split()[0],numpy=np.__version__)
    r.dump(out/'audit.json',report)
    print('audit',report['passed'],report['mechanism_passed'],report['failed'],flush=True)
