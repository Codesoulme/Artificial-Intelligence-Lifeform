"""Independent replay, state continuity, receipts and preregistered paired contrasts."""
import sys,hashlib
import run1195 as x
import planner1195 as planner
from lives1195 import MODES
from individual import course,world,CORE
import numpy as np

FIELDS=('checks','true','missed','pause','wrong','wait','cost','double','skip','continuedCorrect')


def training(out,pilot):
    assert hashlib.sha256(x.FROZEN.read_bytes()).hexdigest()=='20079926cc2a2481f9726ff962792f0bc5ce27e3b0faae0370f19d9b9375a14c'
    assert hashlib.sha256(x.NETWORK.read_bytes()).hexdigest()=='295bfd1c05de02c9432195ab5ac894fc05e18a3d827b2e2f1d71899f355cc934'
    fit=x.load(out/'fit.json.gz');model=x.model(out);n=48 if pilot else 2048
    assert fit['pilot']==pilot and len(fit['curve'])==25
    assert fit['observed']==[x.sample(i) for i in range(n)]
    assert all(len({r[0] for r in obs})==len(obs)==8 for obs in fit['observed'])
    # Scalar forward likelihood on a systematic sample. Unqueried steps propagate time only.
    source=planner.source_prior(model);param=tuple(model['selector']['param'])
    for i in range(0,n,max(1,n//64)):
        seen={t:(a,b,u,v) for t,a,b,u,v in fit['observed'][i]};w=source+[.5]*16+[1.]
        for t in range(16):
            if t in seen:
                a,b,u,v=seen[t];table=planner.emissions(param,(a,b))
                w=[p*row[2*u+v] for p,row in zip(w,table,strict=True)]
            w=planner.transition(w,source)
        ll=[sum(w[:16])]+[w[i]+w[i+1] for i in range(16,32,2)]+[w[-1]]
        assert np.allclose(ll,fit['likelihood'][i],rtol=1e-10,atol=0)
    ll=np.array(fit['likelihood']);mass=np.full(10,.1)
    for step in fit['curve']:
        assert np.allclose(mass,step['mass'],atol=1e-12,rtol=0)
        log=np.log(ll)+np.log(mass);den=np.logaddexp.reduce(log,axis=1)
        assert abs(step['loss']+den.mean())<1e-11
        mass=(1+np.exp(log-den[:,None]).sum(0))/(10+n)
    return model


def replay(rows,trajectory,probs,bonuses,model):
    s=planner.start(model);trace=[]
    for t,((pair,j,truth),(k,w,mask,y,z),pred,b) in enumerate(zip(rows,trajectory,probs,bonuses,strict=True)):
        q=planner.plan(t,pair,j,s,model);ids=q['check'];answers=[truth[i] for i in ids]
        assert ids==x.INDICES[k] and w==q['wait'],(t,ids,k,w,q)
        assert max(abs(a*1e9-v) for a,v in zip(q['joint'],pred,strict=True))<.501 and abs(q['bonus']*1e9-b)<.501
        pause=[q['pause'][answers[0]]] if len(ids)==1 else q['pause']
        assert [int(bool(mask&(1<<i))) for i in (0,1) if i not in ids]==pause
        s=planner.receive(s,q,answers,model);trace.append([q,answers,[[pause,w]],s])
    assert s['excess']==0
    return trace


def tally(rows,block):
    log=block['log'];assert set(log)==set(x.METHODS)
    data=np.array([log[m] for m in x.METHODS],dtype=int)
    assert data.shape==(len(x.METHODS),len(rows),16,5)
    k,wait,mask,ans0,ans1=np.moveaxis(data,-1,0)
    assert (k[:5]==k[0]).all() and (k[[6,10,11]]==k[5]).all()
    assert (mask[4]==3-k[0]).all() and not wait[4].any()
    answers=data[:,:,:,3:];truth=np.array([[rw[2] for rw in world0] for world0 in rows])
    assert np.isin(k,[0,1,2,3]).all() and np.isin(wait,[0,1]).all() and np.isin(mask,[0,1,2,3]).all()
    assert not (k&mask).any()
    checks=(k[:,:,:,None]&np.array([1,2]))!=0;pauses=(mask[:,:,:,None]&np.array([1,2]))!=0
    assert np.array_equal(answers,np.where(checks,truth,-1))
    sizes=checks.sum(-1);assert (sizes.sum(2)==16).all() and not (wait*(sizes!=1)).any()
    assert np.abs((sizes-1).cumsum(2)).max()<=2
    verified=(checks*truth).sum(-1);missed=(~checks*truth).sum(-1);paused=pauses.sum(-1)
    wrong=((~checks & ~pauses)*truth).sum(-1)
    assert np.array_equal(verified+missed,np.broadcast_to(truth.sum(-1),missed.shape))
    cost=100*wrong+25*paused+wait
    safe=2-sizes-paused-wrong
    assert (safe>=0).all() and (missed[:5]==missed[0]).all()
    assert (sizes[7]==[2,0,1,1]*4).all() and (sizes[8]==1).all()
    assert (sizes[9]==np.roll(sizes[0],-1,axis=0)).all()
    metrics=np.stack([sizes,verified,missed,paused,wrong,wait,cost,sizes==2,sizes==0,safe],axis=-1)
    assert (cost[4].sum(1)==400).all()
    return metrics


def phases(arm,seeds,metrics):
    start=np.array([8 if arm=='switch' else x.boundary(seed) for seed in seeds])
    time=np.arange(16);post=time>=start[:,None];dual=post&(metrics[:,:,:,0]==2)
    first=np.where(dual,time,16).min(2);masks=[~post,post&(time<first[:,:,None]),time==first[:,:,None],time>first[:,:,None]]
    assert (sum(m.astype(int) for m in masks)==1).all()
    parts=[]
    for mask in masks:
        mask=np.broadcast_to(mask,dual.shape)
        parts.append(np.column_stack((mask.sum((1,2)),(metrics*mask[:,:,:,None]).sum((1,2)))).tolist())
    short=post&(time<start[:,None]+2)
    firstTwo=np.column_stack((np.full(len(x.METHODS),short.sum()),(metrics*short[:,:,None]).sum((1,2)))).tolist()
    sliced=(metrics*post[:,:,None]).sum(2)
    for i,m in enumerate(x.METHODS):
        assert np.array_equal(sum(np.array(part[i][1:]) for part in parts),metrics[i].sum((0,1)))
        assert parts[2][i][0]==int((first[i]<16).sum())
    return dict(zip(x.METHODS,sliced.tolist(),strict=True)),dict(start=start.tolist(),first=first.tolist(),parts=parts,firstTwo=firstTwo)


def state(f):
    mem=f['snapshot']['body']['memory']
    if 'body' in mem:
        assert x.digest(mem['body'])==mem['sha256']
        return mem['body']['state']
    return mem


def individual(seed,arm,mode,data,trace,model):
    course0=course(seed);rows=x.scene(seed,arm);keys=course0['keys'];old=course0['old'];claims=course0['claims']
    answers=[claims[i] if rows[i//2][2][i%2] else old[i] for i in range(32)]+old[32:]
    target=[v[3] for v in world(seed)['novel']];frames=data['frames']
    assert [f['name'] for f in frames]==['birth','rules','teach']+['receipt']*8+['waiting']+['receipt']*8+['settle','continue','revise']
    novel=[];edits=[];checked=[];pending=[];unseen=[];damaged=0;first=frames[2]['raw'];s=planner.start(model)
    maxnorm=0.;expected=[-1]*39;rejections=[]
    for n,f in enumerate(frames):
        snap=f['snapshot'];body=snap['body'];m=state(f);name=f['name'];act=f['action'];t=body['step']
        assert x.digest(body)==snap['sha256'] and body['seed']==seed and body['mode']==mode
        assert m['seed']==seed and all(np.isfinite(m['gate'])) and np.isfinite(m['places']).all()
        if n:
            assert m['gate']==state(frames[1])['gate']
            novel.append(sum(i==j for i,j in zip(f['rules'],target,strict=True)))
        writes=[];values=[];ok=None
        if name=='teach':writes=list(range(36));values=old[:36];ok=act
        if name=='waiting':
            assert t==8 and body['request']==dict(trace[t][0],claims=claims[16:18],pair=rows[8][0])
        else:assert body['request'] is None
        if name=='receipt':
            q,y,actions,s=trace[t];assert act['plan']==dict(q,claims=claims[2*t:2*t+2],pair=rows[t][0])
            assert act['answers']==y and act['paused']==actions[0][0]
            checked.extend(2*t+i for i in q['check'])
            writes=[2*t+i for i,v in zip(q['check'],y) if v];values=[claims[i] for i in writes];ok=act['ok']
            other=[2*t+i for i in (0,1) if i not in q['check']];unseen.extend(other)
            pending.extend(i for i,v in zip(other,act['paused'],strict=True) if v)
            damaged+=sum(first[i]==old[i]!=f['raw'][i] for i in range(32,36))
        if name=='settle':
            assert len(unseen)==16 and act['extra']==unseen
            writes=[i for i in unseen if answers[i]!=old[i]];values=[answers[i] for i in writes]
            assert act['changed']==writes;ok=act['ok']
            if ok is not False:pending=[];unseen=[]
        if name in ('continue','revise'):
            writes=[36,37];values=[(v+int(name=='revise'))%4 for v in old[36:38]];ok=act
        if writes and not ok:rejections.append(n)
        assert body['pending']==pending and body['unseen']==unseen and body['relation']==s
        assert f['shown']==[-2 if i in pending else v for i,v in enumerate(f['raw'])]
        changed=[] if not n else [i for i,(u,v) in enumerate(zip(m['places'],prev,strict=True)) if u!=v]
        edits.append(changed);prev=m['places']
        if not ok:assert not changed
        if mode in ('bitmap','gate_table','table'):
            assert set(changed)<=set(keys[i] for i in writes)
            if ok:
                for i,v in zip(writes,values,strict=True):expected[i]=v
            assert f['raw']==expected
            if mode=='bitmap':
                bits=int.from_bytes(bytes.fromhex(body['memory']['body']['occupancy']),'little')
                assert bits==sum(1<<k for k,v in zip(keys,expected) if v>=0)
                maxnorm=max(maxnorm,float(np.linalg.norm(m['places'])));assert maxnorm<=3.6
    before=frames[19];settled=frames[20]['raw'];continued=frames[21]['raw'];final=frames[22]['raw']
    assert len(checked)==len(set(checked))==16 and before['snapshot']['body']['step']==15
    un=[i for i in range(32) if i not in checked]
    paused=before['shown'].count(-2);wrong=sum(before['shown'][i] not in (-2,answers[i]) for i in range(32))
    waits=sum(int(a[0]['wait']) for a in trace)
    return dict(novel=novel[0],retained=min(novel),initial=sum(first[i]==old[i] for i in range(36)),
        damage=damaged,wrong=wrong,paused=paused,checks=len(checked),waits=waits,cost=wrong+paused*.25+waits*.01,
        falseAdopted=sum(first[i]!=claims[i]==before['raw'][i] and answers[i]==old[i] for i in range(32)),
        missed=sum(answers[i]!=old[i] for i in un),checkedWrong=sum(before['raw'][i]!=answers[i] for i in checked),
        settled=sum(settled[i]==answers[i] for i in range(36)),continued=sum(continued[i]==old[i] for i in (36,37)),
        revised=sum(final[i]==(old[i]+1)%4 for i in (36,37)),preserved=sum(final[i]==answers[i] for i in range(36)),
        unknown=final[-1]==-1,edits=edits,rejected=rejections,maxnorm=maxnorm,personal=data['personal'],
        snapshot=len(x.encode(frames[11]['snapshot'])),restart=True)


def verify(out,seeds,pilot):
    model=training(out,pilot)
    totals={};people={};examples={};byWorld={};windows={};events={};details={}
    for group,arms in x.GROUPS.items():
        stored=x.load(out/(group+'.json.gz'));assert set(stored)==set(arms)
        for arm in arms:
            x.guard(out);block=stored[arm];log=block['log'];rows=[x.scene(seed,arm) for seed in seeds]
            data=tally(rows,block)
            totals[arm]={m:dict(zip(FIELDS,v)) for m,v in zip(x.METHODS,data.sum((1,2)).tolist(),strict=True)}
            byWorld[arm]=dict(zip(x.METHODS,data.sum(2).tolist(),strict=True));details[arm]=data.sum(1).tolist()
            if arm in ('switch',*x.RENEW):windows[arm],events[arm]=phases(arm,seeds,data)
            for i,rw in enumerate(rows):
                if i%16==0:x.guard(out)
                trace=replay(rw,log['full'][i],block['prob'][i],block['bonus'][i],model)
                if arm in x.LIVES and i==x.LIVES.index(arm):examples[i]=trace
        if group=='renew':
            for i,seed in enumerate(seeds):
                start=x.boundary(seed)
                for a,b,c in (arms[:3],arms[3:]):
                    ra,rb,rc=[x.scene(seed,arm) for arm in (a,b,c)]
                    for t in range(16):
                        assert ra[t][:2]==rb[t][:2]==rc[t][:2] and ra[t][2][0]==rb[t][2][0]==rc[t][2][0]
                        assert (ra[t]!=rb[t])==(t>=start) and (ra[t]!=rc[t])==(start<=t<start+2)
                    for m in x.METHODS:
                        # Shift borrows the next world's entire schedule, including future steps.
                        if m=='shift':continue
                        u,v,w=[stored[arm]['log'][m][i] for arm in (a,b,c)]
                        assert u[:start]==v[:start]==w[:start] and u[start][0]==v[start][0]==w[start][0]
        del stored
    for i,trace in sorted(examples.items()):
        x.guard(out);seed=seeds[i];key=str(seed);arm=x.LIVES[i]
        full,opened,restored=[x.load(out/name)[key] for name in (f'life{i}.json.gz',f'open{i}.json',f'resume{i}.json.gz')]
        assert full['course']==restored['course']==course(seed) and arm==full['arm']==restored['arm']
        cases={}
        for m in MODES:
            series=full['traces'][m];frames=series['frames'];after=restored['traces'][m]
            assert frames[11]['snapshot']==opened[m] and frames[11:]==after['frames'] and series['personal']==after['personal']
            p=individual(seed,arm,m,series,trace,model);cases[m]=p
            if m in ('bitmap','gate_table','table') and not p['rejected']:
                assert round(100*p['cost'])==byWorld[arm]['full'][i][6]
        people[key]=dict(arm=arm,modes=cases,shared=full['shared'])
    assert len(people)==(1 if pilot else 4)
    ix=np.random.default_rng(1195).integers(len(seeds),size=(5000,len(seeds)));tests=[]
    def compare(arms,m,field='cost',limit=None,window=False):
        source=windows if window else byWorld
        def values(k,name):return np.array(source[k][name])[:,FIELDS.index(field)]
        d=sum(values(k,'full')-values(k,m) for k in arms);unit=100 if field=='cost' else 1
        if field=='continuedCorrect':d=-d
        ci=np.quantile(d[ix].mean(1)/unit,[.025,.975]).tolist()
        tests.append(dict(arms=arms,control=m,field=field,window=window,limit=limit,ci=ci,delta=int(d.sum())/unit,mean=float(d.mean()/unit),
            ok=ci[1]<0 if limit is None else ci[1]<=limit,wins=int((d<0).sum()),ties=int((d==0).sum())))
        if m=='shift' and not pilot:
            split=[]
            for parity in (0,1):
                z=d[parity::2];p=np.random.default_rng(1195).integers(len(z),size=(5000,len(z)))
                split.append(np.quantile(z[p].mean(1)/unit,[.025,.975]).tolist())
            tests[-1]['parity']=split
    compare(x.ARMS,'net');compare(x.ARMS,'net','wrong');compare(x.ARMS,'net','missed',.1)
    compare(x.ARMS,'current');compare(x.ARMS,'current','wrong',.1);compare(x.ARMS,'current','missed',.1)
    compare(x.ARMS,'current','continuedCorrect')
    for arms in (x.prev.ARMS,x.BASE):compare(arms,'current','cost',.1)
    for field in ('cost','wrong'):compare(x.CHANGED,'net',field,None,True)
    compare(x.CHANGED,'current','missed',.1,True)
    compare(x.UNCHANGED,'current','cost',.1);compare(x.UNCHANGED,'current','continuedCorrect')
    compare(('switch',),'net','wrong',None,True);compare(('switch',),'current','cost',.1,True)
    for m in ('still','passive'):compare(x.CHANGED,m,'cost',None,True)
    for m in ('uniform','matchedOld','pause','fixed','shift'):compare(x.ARMS,m)
    absent={m:sum(row.count(16) for arm in x.CHANGED for row in [events[arm]['first'][i]]) for i,m in enumerate(x.METHODS)}
    assert len(tests)==23
    paths=[*map(lambda v:x.HERE/v,('PLAN.md','run1195.py','planner1195.py','lives1195.py','verify1195.py')),
           x.FROZEN,x.NETWORK,x.PREV/'run1194.py',x.select.PREV/'run1192.py',x.select.HERE/'run1193.py',x.select.HERE/'planner1193.py',x.HERE.parent/'probe_1191/run1191.py',*[x.select.r.HERE/v for v in ('run1190.py','audit.py','individual.py','results/fit.json.gz')]]
    paths+=[x.HERE.parent/f for f in ('occupancy_1184/reader.py','suspension_1185/run1185.py','surprise_1186/run1186.py','dual_1187/run1187.py','discrete_1188/run1188.py','paired_1189/run1189.py')]
    paths+=[CORE/f for f in ('journey.py','person.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    sources={p.relative_to(x.HERE.parents[1]).as_posix().removeprefix('github_core/'):hashlib.sha256(
        p.read_bytes() if p.suffix=='.gz' else p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths}
    passed={name:not pilot and all(t['ok'] for t in group) for name,group in [('all',tests[:9]),('change',tests[9:16]),('mechanism',tests[16:])]}
    passed['mechanism'] &= absent['full']<absent['passive']
    x.dump(out/'audit.json',dict(model=x.digest(model),pilot=pilot,seeds=seeds,sources=sources,tests=tests,passed=passed,
        totals=totals,people=people,byWorld=byWorld,steps=details,methods=x.METHODS,fields=FIELDS,windows=windows,events=events,absent=absent,
        python=sys.version.split()[0],numpy=np.__version__))
    print('audit',passed,len(people),len(tests),absent,flush=True)
