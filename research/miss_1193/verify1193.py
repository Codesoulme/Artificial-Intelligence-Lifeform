"""Independent replay, state continuity, receipts and preregistered paired contrasts."""
import sys,hashlib
import run1193 as x
import planner1193 as planner
from lives1193 import MODES
from individual import course,world,CORE
import numpy as np

FIELDS=('checks','true','missed','pause','wrong','wait','cost','double','skip','changed')


def replay(rows,trajectory,model,method):
    s=planner.start(model);trace=[]
    for t,((pair,j,truth),(k,w,mask,y,z)) in enumerate(zip(rows,trajectory,strict=True)):
        q=planner.plan(t,pair,j,s,model,method in ('timing','adaptive'),method in ('target','adaptive'));ids=q['check'];answers=[truth[i] for i in ids]
        assert ids==x.INDICES[k] and w==q['wait'],(t,ids,k,w,q)
        pause=[q['pause'][answers[0]]] if len(ids)==1 else q['pause']
        assert [int(bool(mask&(1<<i))) for i in (0,1) if i not in ids]==pause
        s=planner.receive(s,q,answers,model);trace.append([q,answers,[[pause,w]],s])
    assert s['excess']==0
    return trace


def tally(rows,log):
    data=np.array([log[m] for m in x.POLICIES],dtype=int)
    assert data.shape==(len(x.POLICIES),len(rows),16,5)
    k,wait,mask,ans0,ans1=np.moveaxis(data,-1,0)
    answers=data[:,:,:,3:];truth=np.array([[rw[2] for rw in world0] for world0 in rows])
    assert np.isin(k,[0,1,2,3]).all() and np.isin(wait,[0,1]).all() and np.isin(mask,[0,1,2,3]).all()
    assert not (k&mask).any()
    checks=(k[:,:,:,None]&np.array([1,2]))!=0;pauses=(mask[:,:,:,None]&np.array([1,2]))!=0
    assert np.array_equal(answers,np.where(checks,truth,-1))
    sizes=checks.sum(-1);assert (sizes.sum(2)==16).all() and not (wait*(sizes!=1)).any()
    assert np.abs((sizes-1).cumsum(2)).max()<=2
    assert (sizes[4]==np.roll(sizes[0],-1,axis=0)).all()
    assert (sizes[[5,8]]==1).all() and (sizes[[6,9]]==[2,0,1,1,1]*3+[1]).all()
    assert (k[[10,11]]==k[0]).all()
    assert (mask[11]==3-k[11]).all() and not wait[11].any()
    verified=(checks*truth).sum(-1);missed=(~checks*truth).sum(-1);paused=pauses.sum(-1)
    wrong=((~checks & ~pauses)*truth).sum(-1)
    assert np.array_equal(verified+missed,np.broadcast_to(truth.sum(-1),missed.shape))
    cost=100*wrong+25*paused+wait
    metrics=np.stack([sizes,verified,missed,paused,wrong,wait,cost,sizes==2,sizes==0,sizes!=sizes[0]],axis=-1)
    assert (cost[11].sum(1)==400).all()
    return metrics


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


def counterfactual(rows,trace):
    # Re-score only the two single-query actions before looking at either label.
    result=[0]*7
    for (_,_,truth),(q,*_) in zip(rows,trace,strict=True):
        if len(q['check'])!=1:continue
        result[0]+=1
        singles=[a for a in q['options'] if len(a['check'])==1]
        original=min(singles,key=lambda a:a['original']);alt=min(singles,key=lambda a:a['score'])
        assert original['check']==q['check']
        if original['check']==alt['check']:continue
        result[1]+=1
        for sign,option in ((1,alt),(-1,original)):
            j=option['check'][0];miss=truth[1-j];pause=option['pause'][truth[j]]
            wrong=miss*(1-pause);wait=int(option['wait'])
            for i,v in enumerate([miss,wrong,pause,wait,100*wrong+25*pause+wait],2):result[i]+=sign*v
    return result


def verify(out,seeds,pilot):
    assert hashlib.sha256(x.FROZEN.read_bytes()).hexdigest()=='20079926cc2a2481f9726ff962792f0bc5ce27e3b0faae0370f19d9b9375a14c'
    fit=x.load(x.FROZEN);model=fit['history'][-1];assert not fit['pilot'] and len(fit['observations'])==1024
    totals={};details={};scores={};people={};examples={};cross={};misses={};local={};windows={}
    for group,arms in x.GROUPS.items():
        all_data=x.load(out/(group+'.json.gz'));assert set(all_data)==set(arms)
        for arm in arms:
            x.guard(out);log=all_data[arm];rows=[x.scene(seed,arm) for seed in seeds]
            metrics=tally(rows,log);data=metrics.sum(2);steps=metrics.sum(1)
            if arm in ('return','swap'):
                start=11 if arm=='return' else 8
                windows[arm]=dict(zip(x.POLICIES,metrics[:,:,start:].sum(2).tolist(),strict=True))
            misses[arm]=dict(zip(x.POLICIES,data[:,:,2].tolist(),strict=True))
            totals[arm]={m:dict(zip(FIELDS,v)) for m,v in zip(x.POLICIES,data.sum(1).tolist(),strict=True)}
            scores[arm]=dict(zip(x.POLICIES,data[:,:,6].tolist(),strict=True))
            details[arm]=steps.tolist();schedules=[];local[arm]=[]
            for i,rw in enumerate(rows):
                if not i%16:x.guard(out)
                for method in x.POLICIES[:4]:
                    trace=replay(rw,log[method][i],model,method)
                    if method=='adaptive':
                        if arm in x.LIVES and i==x.LIVES.index(arm):examples[i]=trace
                        schedules.append(''.join(str(len(q['check'])) for q,*_ in trace))
                    if method=='old':local[arm].append(counterfactual(rw,trace))
            cross[arm]=dict(distinct=len(set(schedules)),usedBoth=sum('2' in s for s in schedules),
                singleOnly=schedules.count('1'*16),first=schedules[0],matchesNext=sum(a==b for a,b in zip(schedules,schedules[1:]+schedules[:1])))
        del all_data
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
                assert round(100*p['cost'])==scores[arm]['adaptive'][i]
        people[key]=dict(arm=arm,modes=cases,shared=full['shared'])
    assert len(people)==(1 if pilot else 4)
    ix=np.random.default_rng(1193).integers(len(seeds),size=(5000,len(seeds)));tests=[]
    def compare(arms,m,field,limit=None,window=False):
        def values(k,name):
            if window:return np.array(windows[k][name])[:,FIELDS.index(field)]
            return np.array((misses if field=='missed' else scores)[k][name])
        d=sum(values(k,'adaptive')-values(k,m) for k in arms);unit=100 if field=='cost' else 1
        ci=np.quantile(d[ix].mean(1)/unit,[.025,.975]).tolist()
        tests.append(dict(arms=arms,control=m,field=field,window=window,limit=limit,ci=ci,delta=int(d.sum())/unit,mean=float(d.mean()/unit),
            ok=ci[1]<0 if limit is None else ci[1]<=limit,wins=int((d<0).sum()),ties=int((d==0).sum())))
        if m=='shift' and not pilot:
            halves=[]
            for parity in range(2):
                z=d[parity::2];idx=np.random.default_rng(1193).integers(len(z),size=(5000,len(z)))
                halves.append(dict(mean=float(z.mean()/unit),ci=np.quantile(z[idx].mean(1)/unit,[.025,.975]).tolist()))
            tests[-1]['parity']=halves
    existing=x.BASE+x.NOVEL+x.NEW
    for m in ('old','refit'):
        compare(x.BASE,m,'missed');compare(x.BASE,m,'cost',.1)
    compare(existing,'old','missed')
    for arms in (existing,x.NOVEL,x.NEW):compare(arms,'old','cost',.1)
    compare(x.EXTRA,'old','missed');compare(x.EXTRA,'old','cost',.1)
    for field in ('missed','cost'):compare(('return','swap'),'old',field,.1,True)
    for m in ('target','timing','shift','fixed'):compare(x.ARMS,m,'missed')
    compare(x.ARMS,'matchedCount','cost')
    assert len(tests)==17
    missed=sum(totals[k]['adaptive']['missed']-totals[k]['refit']['missed'] for k in existing)
    paths=[*map(lambda v:x.HERE/v,('PLAN.md','run1193.py','planner1193.py','lives1193.py','verify1193.py')),
           x.FROZEN,x.PREV/'run1192.py',x.HERE.parent/'probe_1191/run1191.py',*[x.r.HERE/v for v in ('run1190.py','audit.py','individual.py','results/fit.json.gz')]]
    paths+=[x.HERE.parent/f for f in ('occupancy_1184/reader.py','suspension_1185/run1185.py','surprise_1186/run1186.py','dual_1187/run1187.py','discrete_1188/run1188.py','paired_1189/run1189.py')]
    paths+=[CORE/f for f in ('journey.py','person.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    sources={p.relative_to(x.HERE.parents[1]).as_posix().removeprefix('github_core/'):hashlib.sha256(
        p.read_bytes() if p.suffix=='.gz' else p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths}
    passed=dict(main=not pilot and all(q['ok'] for q in tests[:12]) and missed<=0,
                mechanism=not pilot and all(q['ok'] for q in tests[12:]),missed=not pilot and missed<=0)
    x.dump(out/'audit.json',dict(model=model,pilot=pilot,seeds=seeds,sources=sources,tests=tests,passed=passed,missedDelta=missed,
        totals=totals,people=people,scores=scores,steps=details,schedules=cross,methods=x.POLICIES,fields=FIELDS,
        misses=misses,windows=windows,local=local,localFields=['singles','flips','missed','wrong','pause','wait','cost'],
        python=sys.version.split()[0],numpy=np.__version__))
    print('audit',passed,missed,len(people),len(tests),flush=True)
