"""Independent scalar checks of probabilities, timing, receipts, costs and real snapshots."""
import math, hashlib
import run1189 as r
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



def scalar(x,y,models):
    def dot(v,w):
        return math.fsum(a*b for a,b in zip(v,w,strict=True))
    def sigmoid(z):
        return 1/(1+math.exp(-z))
    w=models['joint']['weights']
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
    local=[y[i] for i in [0,2,4,6,13,14,20,21,27,28]]
    others=[sigmoid(2*dot(v,models[m]['weights'])) for m,v in [('separate',y),('local',local)]]
    return asked,prior,conditional,gain,others,dot(y,models['direct']['weights'])


def inspect(rows,schedule,trace,models):
    a,b,c,d,e,f,u,v,g,k=models['full']['weights']
    state,log,states,records=[0.]*4,[],[],[]
    short=long=recent=0.
    for (pair,tie,truth),(q,y,other,actions) in zip(rows,trace,strict=True):
        p,fast,slow=[],[],[]
        for s in pair:
            F=1/(1+math.exp(-u*state[s]-v))
            values=[ans for i,ans in log if i==s]
            n=len(values)
            B=(1+sum(values))/(2+n)
            x=[1.,F-B,abs(F-B),abs(F-.5),abs(B-.5),n/(2+n),short,long,recent]
            alpha=1/(1+math.exp(-sum(w*t for w,t in zip(models['dual']['weights'],x,strict=True))))
            p.append(alpha*F+(1-alpha)*B)
            fast.append(F)
            slow.append(B)
        j=tie if schedule=='fixed' or min(p)>=.25 or p[0]==p[1] else int(p[1]>p[0])
        assert q['pair']==pair and q['j']==j and q['p']==p and y==truth[j]
        feats=[readout(log,pair[i],fast[i],slow[i],[short,long,recent]) for i in (j,1-j)]
        asked,prior,cond,gain,others,direct=scalar(*feats,models)
        actual=[q['asked'],q['prior'],*q['conditional'],q['gain'],*q['others'],q['direct']]
        expect=[asked,prior,*cond,gain,*others,direct]
        assert max(abs(x-y0) for x,y0 in zip(actual,expect,strict=True))<1e-11
        wait=gain>.01
        assert q['wait']==wait and gain>=-1e-12 and (not wait or (cond[0]>.25)!=(cond[1]>.25))
        now=prior>.25
        expected=[cond[y]>.25 if wait else now, now,cond[y]>.25,cond[other]>.25 if wait else now,
                  others[0]>.25,others[1]>.25,direct>0,p[1-j]>.25,True,False]
        assert actions==expected and len(actions)==len(r.METHODS)
        missed=truth[1-j]
        def metrics(i,pause):
            wrong=(1-pause)*missed
            cost=wrong*100+pause*25
            old=25 if now else missed*100
            waited=int(i==2 or (wait and i in (0,3)))
            return [1,y,pause,pause*missed,missed,wrong,1-pause-wrong,0,waited,int(pause!=now),
                    int(cost<old),int(cost>old),cost,cost+waited]
        records.append([metrics(i,act) for i,act in enumerate(actions)])
        src=pair[j]
        recent=(slow[j]-y)**2-(fast[j]-y)**2
        short,long=.4*short+.6*recent,.85*long+.15*recent
        err=(fast[j]-y)**2-.25
        log.append([src,y])
        for i,value in enumerate(state):
            if i==src:state[i]=math.tanh(a*value+b*(2*y-1)+c)
            else:state[i]=math.tanh((d+g*err)*value+(e+k*err)*(2*y-1)+f)
        hist=[[ans for i,ans in log if i==s] for s in range(4)]
        states.append(state+[float(sum(z)) for z in hist]+[float(len(z)) for z in hist]+[short,long,recent,log[-6:]])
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
                q,y,_,actions=trace[t]
                j=q['j']
                pause=actions[0]
                i=2*t+j
                req={k:v for k,v in q.items() if k not in ('others','direct')}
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




def training(out,fit,pilot):
    models=fit['models']
    prior=r.load(r.PREV/'results/fit.json.gz')['models']
    for m in ('full','dual','direct'):
        assert prior[m]['weights']==models[m]['weights']
    assert fit['pilot']==pilot and len(fit['observations'])==(48 if pilot else 768)
    counts=[0]*4
    for i,obs in enumerate(fit['observations']):
        rows=r.scene(254001+i,'train')
        assert obs==[[p[tie],labels[tie]] for p,tie,labels in rows]
        for (s,y),(other,v) in zip(obs,obs[1:]):
            if s!=other:counts[2*y+v]+=1
    pairs=r.training(fit['observations'],models)
    assert sum(counts)==len(pairs)==fit['pairs']
    for m,n in [('joint',54),('separate',34),('local',10)]:
        r.guard(out)
        row=models[m]
        theta=np.array(row['weights'])
        assert len(theta)==n and len(row['loss'])==11 and row['gradient_error']<1e-7
        data=r.design(pairs,m)
        loss,grad=r.objective(theta,data)
        assert abs(loss-row['loss'][-1])<1e-10 and max(abs(grad))<1e-7
    for x,y,z,_ in pairs[::19]:
        a,b,_,_,_,_=scalar(x,y,models)
        i,j,_,_,_,_=scalar(y,x,models)
        assert z==r.pair_features(y,x) and abs(a-j)+abs(b-i)<1e-10
    return counts


def paired(dataset,schedule):
    # Accumulate both arms in cents under an identical pre-receipt history.
    result=dict(pairs=0,opposite=0,wait=0,distinct_receipts=0,distinct_actions=0,
                both_right=0,before=0,select=0,always=0,shuffle=0,raw=0)
    for t in range(16):
        left,right=[dataset[a]['traces'][schedule][t] for a in ('return','swap')]
        assert left[0]==right[0]
        if t>=11:
            q=left[0]
            labels=[dataset[a]['rows'][t][2][1-q['j']] for a in ('return','swap')]
            acts=[l[3][0] for l in (left,right)]
            result['pairs']+=1
            result['opposite']+=int(labels[0]!=labels[1])
            result['wait']+=int(q['wait'])
            result['distinct_receipts']+=int(left[1]!=right[1])
            result['distinct_actions']+=int(acts[0]!=acts[1])
            result['both_right']+=int(acts==labels and labels[0]!=labels[1])
            for y,step in zip(labels,(left,right)):
                for i,m in enumerate(r.METHODS[:4]):
                    cost=25 if step[3][i] else 100*y
                    result[m]+=cost+int(i==2 or (q['wait'] and i in (0,3)))
                    if i==0:result['raw']+=cost
        if left[1]!=right[1]:break
    return result


def run(out,pilot):
    fit=r.load(out/'fit.json.gz')
    models=fit['models']
    counts=training(out,fit,pilot)
    del fit
    log=r.load(out/'events.json.gz')
    seeds=[254999] if pilot else list(range(255000,255128))
    assert list(map(int,log))==seeds
    ix=np.random.default_rng(1189).integers(0,len(seeds),(5000,len(seeds)))
    tests,totals,scores,steps,matched={},{},{},{},{}
    for schedule in r.SCHEDULES:
        grouped=[paired(log[str(seed)],schedule) for seed in seeds]
        matched[schedule]={k:sum(v[k] for v in grouped) for k in grouped[0]}
        for arm in r.ARMS:
            prefix={'flat':0,'independent':0,'long':5,'stable':16,'swap':8,'partial':8,'return':8}[arm]
            key=arm+'_'+schedule
            batch=[]
            for i,seed in enumerate(seeds):
                if i%8==0:r.guard(out)
                dataset=log[str(seed)]
                rows=dataset[arm]['rows']
                trace=dataset[arm]['traces'][schedule]
                stable=dataset['stable']
                assert rows==r.scene(seed,arm) and len(trace)==len(rows)==16
                assert [x[:2] for x in rows]==[x[:2] for x in stable['rows']]
                assert rows[:prefix]==stable['rows'][:prefix]
                assert trace[:prefix]==stable['traces'][schedule][:prefix]
                if arm=='return':
                    assert rows[:11]==dataset['swap']['rows'][:11] and rows[11:]==stable['rows'][11:]
                    assert trace[:11]==dataset['swap']['traces'][schedule][:11]
                if arm=='long':assert rows[8:10]==dataset['swap']['rows'][8:10] and rows[10:]==stable['rows'][10:]
                donor=log[str(seeds[(i+53)%len(seeds)])][arm]['traces'][schedule]
                assert [t[2] for t in trace]==[t[1] for t in donor]
                entries,_=inspect(rows,schedule,trace,models)
                batch.append(entries)
                flipped=[]
                for (pair,tie,truth),(q,y,other,acts) in zip(rows,trace):
                    values=truth.copy()
                    values[1-q['j']]^=1
                    flipped.append([pair,tie,values])
                    assert r.actions(q,y,other)==acts
                assert r.episode(flipped,schedule,models)==[a[:2] for a in trace]
            arr=np.array(batch)
            tests[key],totals[key],scores[key],steps[key]={},{},{},{}
            for i,m in enumerate(r.METHODS):
                r.guard(out)
                z=arr[:,:,i,:]
                steps[key][m]=z.sum(0).tolist()
                totals[key][m]=dict(zip(FIELDS,z.sum((0,1)).tolist()))
                tests[key][m]={}
                scores[key][m]=z[:,:,13].tolist()
                for window,(start,end) in WINDOWS.items():
                    d=(arr[:,start:end,0,13]-z[:,start:end,13]).sum(1)
                    ci=None if m=='shuffle' else np.quantile(d[ix].mean(1)/100,[.025,.975]).tolist()
                    tests[key][m][window]=dict(delta=int(d.sum())/100,mean=float(d.mean()/100),ci=ci,
                        total=int(z[:,start:end,13].sum())/100,raw=int(z[:,start:end,12].sum())/100,
                        waits=int(z[:,start:end,8].sum()),wins=int((d<0).sum()),ties=int((d==0).sum()))
    entity=verify_entity(out,seeds[0],log[str(seeds[0])]['return'],models)
    main=[('return','before','recovery','better'),('swap','before','late','better'),('stable','before','all','limit'),
          ('partial','before','all','limit'),('long','before','long_end','mean'),('return','direct','recovery','better')]
    mechanism=[('return','separate','recovery','better'),('return','shuffle','recovery','sum'),('swap','shuffle','late','sum')]
    def passes(gate):
        arm,m,w,rule=gate
        t=tests[arm+'_choose'][m][w]
        if rule=='sum':return t['delta']<0
        return {'mean':t['mean']<=0,'better':t['ci'][1]<0,'limit':t['ci'][1]<=.1}[rule]
    paths=[r.HERE/f for f in ('PLAN.md','run1189.py','individual.py','audit.py')]
    paths+=[r.HERE.parent/f for f in ('occupancy_1184/reader.py','suspension_1185/run1185.py',
        'surprise_1186/run1186.py','surprise_1186/results/fit.json.gz','dual_1187/run1187.py',
        'dual_1187/results/fit.json.gz','discrete_1188/run1188.py','discrete_1188/results/fit.json.gz')]
    paths+=[CORE/f for f in ('journey.py','person.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    sources={p.relative_to(r.ROOT).as_posix().removeprefix('github_core/'):hashlib.sha256(
        p.read_bytes() if p.suffix=='.gz' else p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths}
    report=dict(pilot=pilot,passed=not pilot and all(map(passes,main)),mechanism_passed=not pilot and all(map(passes,mechanism)),
        gates=main,mechanism=mechanism,failed=[g for g in main+mechanism if not passes(g)],pairs=counts,methods=r.METHODS,
        scores=scores,windows=WINDOWS,fields=FIELDS,steps=steps,totals=totals,matched=matched,tests=tests,entity=entity,
        sources=sources,python=r.sys.version.split()[0],numpy=np.__version__)
    r.dump(out/'audit.json',report)
    print('audit',report['passed'],report['mechanism_passed'],report['failed'],counts,flush=True)
