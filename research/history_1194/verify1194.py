"""Independent replay, state continuity, receipts and preregistered paired contrasts."""
import sys,hashlib
import run1194 as x
import planner1194 as planner
from lives1194 import MODES
from individual import course,world,CORE
import numpy as np

FIELDS=('checks','true','missed','pause','wrong','wait','cost','double','skip','continuedCorrect')


def training(out,pilot):
    assert hashlib.sha256(x.FROZEN.read_bytes()).hexdigest()=='20079926cc2a2481f9726ff962792f0bc5ce27e3b0faae0370f19d9b9375a14c'
    fit=x.load(out/'fit.json.gz');assert fit['pilot']==pilot
    rows=x.training_rows(pilot);pairs,truth=x.inputs(rows)
    log=x.old.simulate(rows,x.old.old.parameters(x.FROZEN.parent),'adaptive')
    assert np.array_equal(fit['seen'],log[:,:,3:]) and np.array_equal(fit['targets'],truth)
    f=x.features(pairs,x.memory(pairs,log[:,:,3:]))
    assert hashlib.sha256(f.tobytes()).hexdigest()==fit['features']
    for i in range(0,len(rows),max(1,len(rows)//32)):
        state=[[0.]*4 for _ in range(5)]
        for t,(pair,_,_) in enumerate(rows[i]):
            assert np.allclose(planner.vector(state,pair),f[16*i+t],rtol=0,atol=1e-13)
            answers=fit['seen'][i][t];obs={k:2*v-1 for k,v in zip(pair,answers) if v>=0}
            if len(obs)==2:obs[4]=1 if answers[0]==answers[1] else -1
            state=planner.advance(state,obs)
    for name,m in fit['models'].items():
        assert max(m['gradientErrors'])<1e-7 and len(m['loss'])==(2 if pilot else 16)
        weights=[np.array(v) for v in m['params']]
        assert sum(v.size for v in weights)==458
        feat=f[:256]*x.mask(name);p=x.forward(feat,weights)
        assert np.allclose(p[:,[0,2,1,3]],x.forward(feat[:,::-1],weights),rtol=0,atol=1e-12)
    return x.model(out)


def replay(rows,trajectory,current,probs,model,weights):
    s=planner.start(model);trace=[]
    for t,((pair,j,truth),(k,w,mask,y,z),orig,pred) in enumerate(zip(rows,trajectory,current,probs,strict=True)):
        q=planner.plan(t,pair,j,s,model,weights);ids=q['check'];answers=[truth[i] for i in ids]
        assert ids==x.INDICES[k] and w==q['wait']
        assert max(abs(a*1e9-b) for a,b in zip(q['joint'],pred,strict=True))<.501
        for decision,step in ((q,[k,w,mask]),(q['selector'],orig)):
            assert step[0]==k and step[1]==decision['wait']
            pause=[decision['pause'][answers[0]]] if len(ids)==1 else decision['pause']
            assert [int(bool(step[2]&(1<<i))) for i in (0,1) if i not in ids]==pause
        pause=[q['pause'][answers[0]]] if len(ids)==1 else q['pause']
        s=planner.receive(s,q,answers,model);trace.append([q,answers,[[pause,w]],s])
    assert s['excess']==0
    return trace


def tally(rows,block):
    log=block['log'];assert set(log)==set(x.METHODS)
    data=np.array([log[m] for m in x.METHODS],dtype=int)
    assert data.shape==(len(x.METHODS),len(rows),16,5)
    k,wait,mask,ans0,ans1=np.moveaxis(data,-1,0)
    assert (k[:9]==k[0]).all() and (k[9]==k[10]).all()
    assert (mask[8]==3-k[8]).all() and not wait[[5,8]].any()
    assert (mask[8]&k[8]==0).all()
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
    assert (safe>=0).all() and (missed[:9]==missed[0]).all() and (missed[9]==missed[10]).all()
    metrics=np.stack([sizes,verified,missed,paused,wrong,wait,cost,sizes==2,sizes==0,safe],axis=-1)
    assert (cost[8].sum(1)==400).all()
    # Both selectors saw exactly the same single item on the current step.
    loc=(sizes[0]==1)&(k[0]==k[9]);hybrid=[]
    for actions in [data[0,:,:,1:3],*block['hybrid'],data[10,:,:,1:3]]:
        w,m=np.moveaxis(np.array(actions),-1,0)
        assert (m&k[0])[loc].sum()==0 and np.isin(m[loc],[0,1,2]).all()
        p=(m>0).astype(int);bad=(1-p)*missed[0]
        hybrid.append([int(v[loc].sum()) for v in (p,bad,w,25*p+100*bad+w)])
    return metrics,dict(steps=int(loc.sum()),effects=hybrid)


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
    model=training(out,pilot);weights=[np.array(v) for v in model['weights']]
    totals={};people={};examples={};byWorld={};windows={};mix={};details={}
    for group,arms in x.GROUPS.items():
        stored=x.load(out/(group+'.json.gz'));assert set(stored)==set(arms)
        for arm in arms:
            x.guard(out);block=stored[arm];log=block['log'];rows=[x.scene(seed,arm) for seed in seeds]
            metrics,mix[arm]=tally(rows,block)
            totals[arm]={m:dict(zip(FIELDS,v)) for m,v in zip(x.METHODS,metrics.sum((1,2)).tolist(),strict=True)}
            byWorld[arm]=dict(zip(x.METHODS,metrics.sum(2).tolist(),strict=True));details[arm]=metrics.sum(1).tolist()
            if arm in ('return','swap'):
                start=11 if arm=='return' else 8
                windows[arm]=dict(zip(x.METHODS,metrics[:,:,start:].sum(2).tolist(),strict=True))
            for i,rw in enumerate(rows):
                if i%16==0:x.guard(out)
                trace=replay(rw,log['full'][i],log['current'][i],block['prob'][i],model,weights)
                if arm in x.LIVES and i==x.LIVES.index(arm):examples[i]=trace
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
    ix=np.random.default_rng(1194).integers(len(seeds),size=(5000,len(seeds)));tests=[]
    def compare(arms,m,field='cost',limit=None,window=False):
        source=windows if window else byWorld
        def values(k,name):return np.array(source[k][name])[:,FIELDS.index(field)]
        d=sum(values(k,'full')-values(k,m) for k in arms);unit=100 if field=='cost' else 1
        ci=np.quantile(d[ix].mean(1)/unit,[.025,.975]).tolist()
        tests.append(dict(arms=arms,control=m,field=field,window=window,limit=limit,ci=ci,delta=int(d.sum())/unit,mean=float(d.mean()/unit),
            ok=ci[1]<0 if limit is None else ci[1]<=limit,wins=int((d<0).sum()),ties=int((d==0).sum())))
    compare(x.ARMS,'current');compare(x.ARMS,'current','pause');compare(x.ARMS,'current','wrong',.1)
    for group in (x.old.ARMS,x.BASE):compare(group,'current')
    for group in (x.NOVEL,x.NEW,x.EXTRA,x.CROSS):compare(group,'current','cost',.1)
    compare(('return','swap'),'current','cost',.1,True);compare(x.CROSS,'current','wrong',.1)
    compare(x.ARMS,'previous','cost',.1)
    for field in ('wrong','missed'):compare(x.ARMS,'previous',field)
    for m in ('noSource','noPair','reset','noWait','count','pause'):compare(x.ARMS,m)
    assert len(tests)==20
    paths=[*map(lambda v:x.HERE/v,('PLAN.md','run1194.py','planner1194.py','lives1194.py','verify1194.py')),
           x.FROZEN,x.old.PREV/'run1192.py',x.PREV/'run1193.py',x.PREV/'planner1193.py',x.HERE.parent/'probe_1191/run1191.py',*[x.old.r.HERE/v for v in ('run1190.py','audit.py','individual.py','results/fit.json.gz')]]
    paths+=[x.HERE.parent/f for f in ('occupancy_1184/reader.py','suspension_1185/run1185.py','surprise_1186/run1186.py','dual_1187/run1187.py','discrete_1188/run1188.py','paired_1189/run1189.py')]
    paths+=[CORE/f for f in ('journey.py','person.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    sources={p.relative_to(x.HERE.parents[1]).as_posix().removeprefix('github_core/'):hashlib.sha256(
        p.read_bytes() if p.suffix=='.gz' else p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths}
    passed={name:not pilot and all(t['ok'] for t in group) for name,group in [('same',tests[:11]),('cross',tests[11:14]),('mechanism',tests[14:])]}
    x.dump(out/'audit.json',dict(model=x.digest(model),pilot=pilot,seeds=seeds,sources=sources,tests=tests,passed=passed,
        totals=totals,people=people,byWorld=byWorld,steps=details,methods=x.METHODS,fields=FIELDS,windows=windows,hybrid=mix,
        python=sys.version.split()[0],numpy=np.__version__))
    print('audit',passed,len(people),len(tests),flush=True)
