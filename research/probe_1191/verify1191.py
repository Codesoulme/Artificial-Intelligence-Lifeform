"""Replay costs from the public world and saved choices, then verify each person's full trajectory."""
from itertools import permutations
import sys, hashlib
import run1191 as x
from lives1191 import MODES
from individual import course, world, CORE
import numpy as np


def tally(seed,arm,stage,saved):
    rows=x.scene(seed,arm);probe=stage=='pairs'
    methods=x.PROBE if probe else x.OLD
    totals=[[0]*7 for _ in methods];signs=[]
    for t,((pair,j,truth),entry) in enumerate(zip(rows,saved['trace'],strict=True)):
        if probe:
            plan,answers,acts,s=entry
            ids=[j,1-j] if t in (0,5,10) else [] if t in (1,6,11) else [j]
            assert ids==plan['check'] and answers==[truth[i] for i in ids]
            if len(ids)==2:signs.append(1 if answers[0]==answers[1] else -1)
            w=sum(3*sign/4**(k+1) for k,sign in enumerate(reversed(signs)))
            assert s==dict(w=w,last=signs[-1],signed=sum(signs),n=len(signs))
            for i,coefficient in enumerate((w,signs[-1],sum(signs)/(1+len(signs)),0)):
                if len(ids)==1:
                    # Positive net value iff the less likely conditional outcome has p < .23.
                    wait=abs(coefficient)>.54
                    pause=not wait or (2*answers[0]-1)*coefficient>0
                    assert acts[i]==[[pause],wait]
                else:assert acts[i]==[[1]*(2-len(ids)),0]
            assert acts[0][1]==plan['wait']
        else:
            a,y,options=entry;ids=[a];assert y==truth[a] and (stage!='fixed' or a==j)
            acts=[[[p],v] for p,v in options]
        other=[truth[i] for i in (0,1) if i not in ids]
        for (pauses,wait),u in zip(acts,totals,strict=True):
            assert len(other)==len(pauses) and (not wait or len(ids)==1)
            u[0]+=len(ids);u[1]+=sum(truth[i] for i in ids);u[2]+=sum(other);u[5]+=wait
            u[6]+=wait
            for label,pause in zip(other,pauses):
                if pause:u[3]+=1;u[6]+=25
                elif label:u[4]+=1;u[6]+=100
    assert totals==saved['total'] and all(z[0]==16 and z[1]+z[2]==sum(sum(v) for _,_,v in rows) for z in totals)
    return totals


def state(f):
    mem=f['snapshot']['body']['memory']
    if 'body' in mem:
        assert x.digest(mem['body'])==mem['sha256']
        return mem['body']['state']
    return mem


def individual(seed,arm,mode,data,trace):
    course0=course(seed);rows=x.scene(seed,arm);keys=course0['keys'];old=course0['old'];claims=course0['claims']
    answers=[claims[i] if rows[i//2][2][i%2] else old[i] for i in range(32)]+old[32:]
    target=[v[3] for v in world(seed)['novel']];frames=data['frames']
    assert [f['name'] for f in frames]==['birth','rules','teach']+['receipt']*8+['waiting']+['receipt']*8+['settle','continue','revise']
    novel=[];edits=[];checked=[];pending=[];unseen=[];damaged=0;first=frames[2]['raw'];s=x.initial()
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
    arrays={};traces={};totals={};scores={};decomp={}
    for stage in ('choose','fixed','pairs'):
        log=x.load(out/(stage+'.json.gz'));assert list(map(int,log))==seeds
        methods=x.PROBE if stage=='pairs' else x.OLD
        if stage=='pairs':traces=log
        for arm in (x.BASE if stage=='choose' else x.BASE+x.NOVEL):
            x.guard(out);k=stage+'_'+arm
            data=np.array([tally(i,arm,stage,log[str(i)][arm]) for i in seeds],dtype=np.int64)
            if stage=='fixed' and arm in x.NOVEL:
                assert all(log[str(i)][arm]['trace']==log[str(i)]['same']['trace'] for i in seeds)
            totals[k]={m:dict(zip(x.FIELDS,v,strict=True)) for m,v in zip(methods,data.sum(0).tolist(),strict=True)}
            arrays[k]={m:data[:,i,-1] for i,m in enumerate(methods)}
            scores[k]={m:v.tolist() for m,v in arrays[k].items()}
    ix=np.random.default_rng(1191).integers(0,len(seeds),(5000,len(seeds)))
    tests=[]
    def total(stage,arms,method):return sum(arrays[stage+'_'+a][method] for a in arms)
    def compare(group,arms,left,right,limit=None):
        a,b=[total(stage,arms,m) for stage,m in (left,right)];d=a-b
        ci=np.quantile(d[ix].mean(1)/100,[.025,.975]).tolist()
        tests.append(dict(group=group,arms=arms,left=left,right=right,delta=int(d.sum())/100,
            mean=float(d.mean()/100),ci=ci,limit=limit,ok=ci[1]<0 if limit is None else ci[1]<=limit,
            wins=int((d<0).sum()),ties=int((d==0).sum())))
    for stage in ('choose','fixed'):
        for m in ('mix0','never','direct'):compare('transfer',x.BASE,(stage,'mix7'),(stage,m))
        for arm in x.BASE[:3]:compare('stability',[arm],(stage,'mix7'),(stage,'direct'),.1)
        v=[int(total(stage,x.BASE,'mix'+str(i)).sum()) for i in range(8)]
        effects=[0]*3
        for order in permutations(range(3)):
            mask=0
            for bit in order:
                new=mask|(1<<bit);effects[bit]+=v[new]-v[mask];mask=new
        assert sum(effects)==6*(v[7]-v[0]);decomp[stage]=dict(cents=v,changes=[a/600 for a in effects])
    candidate=('pairs','delta')
    for arm in x.NOVEL[:2]:
        for ctrl in (('fixed','mix7'),('pairs','pause')):compare('pairs',[arm],candidate,ctrl)
    compare('pairs',x.NOVEL[2:4],candidate,('pairs','pause'))
    for arm in x.NOVEL[4:]:compare('pairs',[arm],candidate,('pairs','pause'),.1)
    for m in ('last','count'):compare('specific',x.NOVEL,candidate,('pairs',m))
    compare('specific',x.BASE,candidate,('fixed','mix7'),.1)
    people={}
    for k in range(1 if pilot else 3):
        x.guard(out);life=x.load(out/f'life{k}.json.gz');saved=x.load(out/f'open{k}.json');restart=x.load(out/f'resume{k}.json.gz')
        assert list(life)==list(saved)==list(restart)==list(map(str,seeds[2*k:2*k+2]))
        for key,v in life.items():
            seed=int(key);arm=x.NOVEL[seeds.index(seed)];rec=traces[key][arm];trace=rec['trace']
            assert v['arm']==restart[key]['arm']==arm and v['course']==restart[key]['course']==course(seed)
            cases={}
            for m in MODES:
                series=v['traces'][m];frames=series['frames'];after=restart[key]['traces'][m]
                assert frames[11]['snapshot']==saved[key][m] and frames[11:]==after['frames'] and series['personal']==after['personal']
                a=individual(seed,arm,m,series,trace);cases[m]=a
                assert [a[i] for i in ('checks','missed','paused','waits')]==[rec['total'][0][i] for i in (0,2,3,5)]
                if m in ('bitmap','gate_table','table') and not a['rejected']:
                    assert a['wrong']==rec['total'][0][4] and round(a['cost']*100)==rec['total'][0][-1]
            people[key]=dict(arm=arm,shared=v['shared'],modes=cases)
    sources={}
    paths=[x.HERE/n for n in ('PLAN.md','run1191.py','lives1191.py','verify1191.py')]
    paths+=[x.PREV/n for n in ('run1190.py','audit.py','individual.py','results/fit.json.gz')]
    paths+=[x.HERE.parent/n for n in ('occupancy_1184/reader.py','suspension_1185/run1185.py','surprise_1186/run1186.py','dual_1187/run1187.py','discrete_1188/run1188.py','paired_1189/run1189.py')]
    paths+=[CORE/n for n in ('journey.py','person.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    for p in paths:
        raw=p.read_bytes();sources[p.relative_to(x.HERE.parents[1]).as_posix().removeprefix('github_core/')]=hashlib.sha256(raw if p.suffix=='.gz' else raw.replace(b'\r\n',b'\n')).hexdigest()
    passed={g:not pilot and all(q['ok'] for q in tests if q['group']==g) for g in ('transfer','stability','pairs','specific')}
    summary=dict(pilot=pilot,seeds=seeds,sources=sources,tests=tests,passed=passed,totals=totals,people=people,
                 scores=scores,decomposition=decomp,python=sys.version.split()[0],numpy=np.__version__,methods=[x.OLD,x.PROBE])
    x.dump(out/'audit.json',summary);print('audit',passed,len(people),len(tests),flush=True)
