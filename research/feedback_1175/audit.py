"""Scalar replay of every training and test trajectory, plus a fresh-process continuation."""
import gzip
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'timing_1172'
spec = importlib.util.spec_from_file_location('timing_checks',PRIOR/'audit.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
import numpy as np
from person import Backbone, Person, public_seed, digest

ROUTES = ['mix_age','mix_check','mix_other','oldest','check','other','alternate']
KEYS = [15,37,72,79,88,93,12,28,54,66,8,19,46,58]
READERS = ('logged','dense','own','latest')


def coins(w):
    return np.random.default_rng(w['seed']+1175000).integers(16,size=32).tolist()


def act(w,t,name,coin,mem,wait,p):
    types = [old.vote(v)[0] for v in w['votes'][t]]
    age,own,fast,cell = [],[],[],[]
    recent = wait[::-1]+[-1]*(2-len(wait))+[a//2 for a in mem]
    for c in (0,1):
        age.append(1+recent.index(c) if c in recent else 10)
        prob = p('own',old.vector(mem,c))
        same = [v%2 for v in mem if v//2==c]
        other = [v%2 for v in mem if v//2!=c]
        own.append(int(prob>=.5))
        fast.append(same[0] if same else own[-1])
        cell.append(int(len(same)>1 and same[0]==same[1])+2*int(len(set(other[:2]))==2)+4*int(abs(prob-.5)>=.25))
    conflicts = [c for c in (0,1) if own[c]!=fast[c]]
    if name=='alternate':
        first = old.issue(w,t,name)
    else:
        rank = age
        if max(age)<4 and len(conflicts)==1 and name not in ('mix_age','oldest'):
            wanted = conflicts[0]^int(name.endswith('other'))
            rank = [1-wanted,wanted]
        first = max(((w['order'][t]+i)%4 for i in range(4)),key=lambda j:rank[types[j]])
    q = coin if name.startswith('mix_') and coin<4 else first
    return q,first,own,fast,cell


def decide(fit,own,fast,cell,latest):
    choices = dict(own=own,latest=latest)
    for reader in ('logged','dense'):
        gate = fit[reader]['gate']
        choices[reader] = [fast[c] if gate[cell[c]] else own[c] for c in (0,1)]
    return choices


def verify_training(fit,p):
    assert fit['net']==dict(own=json.loads((PRIOR/'results/report.json').read_bytes())['fit']['own'])
    rng = np.random.default_rng(1175)
    allocation = [rng.permutation([0]*16+[1]*16+[2]*16).tolist() for _ in range(16)]
    arms = ['keep','split','unanimous','both','pulse3','pulse7','split3','unanimous7']
    counts = {m:[[0,0] for _ in range(8)] for m in READERS[:2]}
    loss = {m:[0]*3 for m in counts}
    assignments,queries,firsts,hits = [],[],[],[]
    for i,w0 in enumerate(old.source.env.worlds(range(226000,226768))):
        w = old.source.extend(w0)
        route = allocation[8*(i//384)+i%8][i%384//8]
        assignments.append(route)
        wait,mem,qlog,preferred,h = [],[],[],[],[]
        for t,coin in enumerate(coins(w)):
            if t>=3:
                mem = [2*wait.pop(0)+h[t-3]]+mem[:7]
            q,f,own,fast,cells = act(w,t,ROUTES[route],coin,mem,wait,p)
            qlog.append(q);preferred.append(f)
            for j,v in enumerate(w['votes'][t]):
                c = old.vote(v)[0]
                truth = old.target(w,t,j,arms[i%8])
                if j==q:
                    wait.append(c);h.append(truth)
                for m in counts:
                    if m=='logged' and j!=q:
                        continue
                    weight = 13 if m=='logged' and j!=f else 1
                    cell = cells[c]
                    bucket = counts[m][cell]
                    if i<384:
                        if own[c]!=fast[c]:
                            bucket[0] += weight*(own[c]!=truth)
                            bucket[1] += weight*(fast[c]!=truth)
                    else:
                        prediction = fast[c] if bucket[0]>bucket[1] else own[c]
                        loss[m][route] += weight*(prediction!=truth)
        queries.append(qlog);firsts.append(preferred);hits.append(h)
    assert fit['digest']==digest([assignments,queries,firsts,hits]) and fit['flips']==73728
    for m in counts:
        gate = [x>y for x,y in counts[m]]
        assert fit[m]==dict(counts=counts[m],gate=gate,selection=loss[m],route=ROUTES[loss[m].index(min(loss[m]))])


def replay(w,arm,policy,q,hits,detail,fit,p,ref,main):
    start = w['cut']+{'return':5,'noise':3}.get(arm,0)
    affected = {'split':{1},'unanimous':{0},'both':{0,1},'return':{0,1}}.get(arm,set())
    assert len(q)==32 and len(hits)==29 and set(detail)==set(READERS)
    mem,wait,latest = [],[],[1,1]
    reached = {}
    rows = {m:[0]*14 for m in READERS}
    for t,coin in enumerate(coins(w)):
        if t>=3:
            j = t-3
            c = wait.pop(0)
            hit = old.target(w,j,q[j],arm)^int(arm=='noise' and j==w['cut'])
            assert hit==hits[j]
            mem = [2*c+hit]+mem[:7]
            latest[c] = hit
            if c in affected and j>=start and t<start+8:
                reached.setdefault(c,t-start)
        choice,_,own,fast,cells = act(w,t,policy,coin,mem,wait,p)
        assert choice==q[t],(w['seed'],arm,policy,t,q[t],choice)
        wait.append(old.vote(w['votes'][t][choice])[0])
        values = decide(fit,own,fast,cells,latest)
        for m,decision in values.items():
            assert decision==[(detail[m][0][t//4]>>(2*(t%4)+c))&1 for c in (0,1)]
            rows[m][7] += wait[-1]
        for j,v in enumerate(w['votes'][t]):
            c = old.vote(v)[0]
            truth = old.target(w,t,j,arm)
            if policy==main:
                ref[t,j] = values['logged'][c]!=truth
            for name,decision in values.items():
                score = rows[name]
                bad = int(decision[c]!=truth)
                score[0] += bad
                if 0<=t-start<8:
                    score[1] += bad
                    score[3] += bad*int(len(affected)==1 and c not in affected)
                    if t-start>=3:
                        score[2] += bad
                        score[8] += int(bad and not ref[t,j])
                        score[9] += int(not bad and ref[t,j])
                        score[10+int(bool(reached))] += bad
                        if c in affected and c not in reached:
                            score[12] += bad
                            score[13] += 1
    for m,v in rows.items():
        v[4:7] = [len(affected)-len(reached),sum(reached.values()),len(reached)]
        assert v==detail[m][1],(w['seed'],arm,policy,m,v,detail[m][1])
    return rows


def paired(w,events,totals):
    cut = w['cut']
    def decision(branch,t,c):
        return (events[branch][1][t//4]>>(2*(t%4)+c))&1
    c = old.vote(w['votes'][cut][events['noise'][0][cut]])[0]
    for t in range(cut+4):
        assert events['noise'][0][t]==events['both'][0][t]
        assert all(decision('noise',t,z)==decision('both',t,z) for z in (0,1))
    for d,row in enumerate(totals):
        t = cut+3+d
        a,b,r = [decision(branch,t,c) for branch in ('keep','noise','both')]
        row[0] += b!=r
        row[4] += a!=b
        row[5] += a!=r
        for j,v in enumerate(w['votes'][t]):
            if old.vote(v)[0]==c:
                stable = old.target(w,t,j,'keep')
                row[1] += 1
                row[2] += (b!=stable)-(a!=stable)
                row[3] += (a==stable)-(r==stable)


def check_core(demo,w,events,fit,p):
    q,ans,detail = events
    seed,trace = demo['seed'],demo['trace']
    assert seed==w['seed'] and len(trace)==33
    backbone = Backbone(public_seed(seed))
    queue,memory = [],[]
    for u,item in enumerate(trace):
        individual = Person.restore(item['state'],item['sha'],'core',seed,backbone)
        rows = individual.directions(KEYS).tolist()
        assert rows[10:]==[2,3,2,3]
        if u:
            t = u-1
            if t>=3:
                j,a,c,m = queue.pop(0)
                assert [j,a,ans[j]]==item['receipt'] and j==t-3
                memory = [2*c+ans[j]]+memory[:7]
            else:
                assert item['receipt'] is None
            a = q[t]
            assert item['q']==a
            queue.append([t,a,*old.vote(w['votes'][t][a])])
            assert set(np.flatnonzero((individual.places!=previous).any(1)))<=set(KEYS[:10])
            assert item['accept']==[(detail['logged'][0][t//4]>>(2*(t%4)+c))&1 for c in (0,1)]
            assert item['answers']==[m if item['accept'][c] else 1-m for c,m in map(old.vote,w['votes'][t])]
        previous = individual.places
        assert rows[:10]==memory+[0]*(8-len(memory))+list(divmod(len(memory),4))
        assert queue==item['pending'] and digest([individual.state(),queue])==item['combined']
    mid = trace[16]
    individual = Person.restore(mid['state'],mid['sha'],'core',seed,backbone)
    queue = mid['pending'].copy()
    for t in range(16,32):
        j,a,c,m = queue.pop(0)
        bit = old.target(w,j,a,'return')
        prev = individual.directions(KEYS[:8]).tolist()
        individual.lesson(KEYS[:10],[2*c+bit]+prev[:7]+[2,0])
        mem = individual.directions(KEYS[:8]).tolist()
        qnew,_,slow,fast,cells = act(w,t,fit['logged']['route'],coins(w)[t],mem,[z[2] for z in queue],p)
        own = decide(fit,slow,fast,cells,None)['logged']
        queue.append([t,qnew,*old.vote(w['votes'][t][qnew])])
        item = trace[t+1]
        assert digest([individual.state(),queue])==item['combined'] and item['accept']==own and item['q']==qnew
    assert demo['mismatch']==0



def audit(dest):
    r = json.loads((dest/'report.json').read_bytes())
    seeds = r['seeds']
    assert seeds in ([226999],list(range(227000,227128)))
    fit = r['fit']
    p = old.scorer(fit['net'])
    verify_training(fit,p)
    main = fit['logged']['route']
    key = main+'/logged'
    assert r['main']==key
    rows,ws = {},{}
    events = {s:{} for s in seeds}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        for w in old.source.env.worlds(seeds):
            v = json.loads(next(f))
            assert v==old.source.extend(w)
            ws[w['seed']] = v
        for arm in old.ARMS:
            reference = {s:{} for s in seeds}
            for policy in [main]+[m for m in ROUTES if m!=main]:
                for s in seeds:
                    b,method,num,q,ans,detail = json.loads(next(f))
                    assert (b,method,num)==(arm,policy,s)
                    scores = replay(ws[s],arm,policy,q,ans,detail,fit,p,reference[s],main)
                    if policy==main:
                        events[s][arm] = q,detail['logged'][0]
                        if arm=='return' and s==seeds[0]:
                            first = q,ans,detail
                    for m,v in scores.items():
                        rows.setdefault(f'{arm}/{policy}/{m}',[]).append(v)
        assert not f.read()
    contrast = [[0]*6 for _ in range(8)]
    for s in seeds:
        paired(ws[s],events[s],contrast)
    assert contrast==r['contrast']
    totals = {k:np.sum(v,axis=0).tolist() for k,v in rows.items()}
    assert totals==r['totals']
    core = json.loads((dest/'core.json').read_bytes())
    check_core(core,ws[seeds[0]],first,fit,p)
    names = [k[5:] for k in rows if k.startswith('keep/')]
    primary = {m:sum(np.array(rows[b+'/'+m])[:,2] for b in old.ARMS[2:]) for m in names}
    miss = {m:sum(totals[b+'/'+m][4] for b in old.ARMS[2:]) for m in names}
    assert {m:int(z.sum()) for m,z in primary.items()}==r['primary'] and miss==r['miss']
    draws = np.random.default_rng(1175).integers(len(seeds),size=(5000,len(seeds)))
    gates = dict(core=True,coverage=miss[key]<=miss['alternate/own'])
    for m,v in primary.items():
        diff = primary[key]-v
        ci = np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist()
        assert r['tests'][m]==dict(diff=int(diff.sum()),ci=ci,wins=int((diff<0).sum()),ties=int((diff==0).sum()))
        if m in ['alternate/own','oldest/own','alternate/latest','oldest/latest']:
            gates[m] = ci[1]<0
    for b,j in [('keep',0),('noise',1),('split',3),('unanimous',3)]:
        gates[b] = totals[b+'/'+key][j]<=totals[b+'/alternate/own'][j]
    assert gates==r['gates'] and r['passed']==(all(gates.values()) if len(seeds)>1 else None)
    print('verified',len(seeds)*168,'trajectories, training, paired contrast, 33 states and 16 resumed steps')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
