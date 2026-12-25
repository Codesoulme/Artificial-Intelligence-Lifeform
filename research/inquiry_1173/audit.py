"""Recompute gains, actions, paired errors and Core continuation without the new policy code."""
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'timing_1172'
sys.path.insert(0,str(PRIOR))
import audit as old
import numpy as np
from person import Backbone, Person, public_seed, digest

POLICIES = ('probe','alternate','local','oldest','random','uncapped')
READERS = ('own','full','latest')
ARMS = ('keep','noise','split','unanimous','both','return')
KEYS = [15,37,72,79,88,93,12,28,54,66,8,19,46,58]


def features(mem,wait,types,c,p):
    v = old.vector(mem,c)
    u = p('own',v)
    f = p('full',v)
    recent = list(reversed(wait))+[-1]*(2-len(wait))+[a//2 for a in mem]
    age = next((j+1 for j,k in enumerate(recent) if k==c),10)
    base = [c,types.count(c)/4,int(recent[0]==c),int(recent[1]==c),age/10,u,2*min(u,1-u),
            int(v[1]!=0 and (v[1]>0)!=(u>=.5))]
    cross = [abs(u-f),int((u>=.5)!=(f>=.5)),2*min(f,1-f),int(v[5]*v[6]<0)]
    return base,cross,age,f


def row(x):
    return [1]+x+[v*(x[2]+x[3]) for v in x]


def check_fit(fit,p):
    source = json.loads((PRIOR/'results/report.json').read_bytes())['fit']
    assert all(fit[m]==source[m] for m in ('own','full'))
    arms = ('keep','split','unanimous','both','pulse3','pulse7','split3','unanimous7')
    queries,kinds,hits = [],[],[]
    rewards = []
    samples = {'local':[],'probe':[]}
    for i,init in enumerate(old.source.env.worlds(range(222000,222768))):
        w = old.source.extend(init)
        q = w['order']
        k = [old.vote(w['votes'][t][j])[0] for t,j in enumerate(q)]
        y = [old.target(w,t,j,arms[i%8]) for t,j in enumerate(q)]
        queries.append(q);kinds.append(k);hits.append(y)
        memory = [[2*k[j]+y[j] for j in range(t-3,max(-1,t-11),-1)] for t in range(32)]
        gains = []
        for j in range(26):
            types = [old.vote(v)[0] for v in w['votes'][j]]
            b,x,_,_ = features(memory[j],k[max(0,j-2):j],types,k[j],p)
            samples['local'].append(row(b));samples['probe'].append(row(b+x))
            gain = 0
            for t in range(j+3,j+7):
                c = k[t]
                def error(skip):
                    # Keep age of every surviving measurement, compress only its rank.
                    v = [2*c-1]+[0]*16
                    used = 0
                    for idx in range(t-3,max(-1,t-11),-1):
                        if k[idx]!=c or idx==skip:
                            continue
                        used += 1
                        v[used] = 2*y[idx]-1
                        v[8+used] = 8-(t-3-idx)
                        if used==4:
                            break
                    return int((p('own',tuple(v))>=.5)!=y[t])
                gain += error(j)-error(None)
            gains.append(gain)
        rewards.append(gains)
    assert fit['training']['probes']==digest([queries,kinds,hits])
    assert fit['training']['returns']==digest(rewards)
    y = np.array(rewards).ravel()
    assert np.bincount(y+4,minlength=9).tolist()==fit['training']['histogram']
    for m,examples in samples.items():
        a = np.array(examples)
        beta = np.array(fit[m]['coef'])
        residual = a@beta-y
        grad = a.T@residual
        grad[1:] += 8*beta[1:]
        assert max(abs(grad))<1e-7 and abs(np.mean(residual**2)-fit[m]['mse'])<1e-11


def ask(w,t,policy,mem,wait,fit,p):
    kinds = [old.vote(v)[0] for v in w['votes'][t]]
    first = w['order'][t]
    ranks = {'local':[],'probe':[],'neutral':[],'oldest':[]}
    own,full = [],[]
    for c in (0,1):
        b,x,age,f = features(mem,wait,kinds,c,p)
        own.append(int(b[5]>=.5));full.append(int(f>=.5))
        ranks['oldest'].append(age)
        for name,extra in [('local',[]),('probe',x),('neutral',[0,0,b[6],0])]:
            model = fit['local' if name=='local' else 'probe']
            ranks[name].append(sum(v*z for v,z in zip(row(b+extra),model['coef'],strict=True)))
    cap = max(ranks['oldest'])>=4
    def pick(name):
        if name=='random':
            return first
        if name=='alternate':
            return old.issue(w,t,'alternate')
        score = ranks['probe' if name=='uncapped' else 'oldest' if cap else name]
        return max(((first+j)%4 for j in range(4)),key=lambda a:score[kinds[a]])
    return pick(policy),own,full,[pick('local'),pick('neutral'),pick('uncapped'),int(cap)]


def replay(w,arm,policy,q,ans,detail,diag,fit,p,ref):
    cut = w['cut']
    start = cut+{'noise':3,'return':5}.get(arm,0)
    affected = {'split':{1},'unanimous':{0},'both':{0,1},'return':{0,1}}.get(arm,set())
    names = READERS if policy in POLICIES[:2] else ('own',)
    assert len(q)==32 and len(ans)==29 and set(detail)==set(names)
    assert (diag is not None)==(policy=='probe')
    scores = {r:[0]*14 for r in names}
    mem,wait,latest = [],[],[1,1]
    reached = {}
    for t in range(32):
        if t>=3:
            j = t-3
            c = wait.pop(0)
            bit = old.target(w,j,q[j],arm)^int(arm=='noise' and j==cut)
            assert bit==ans[j]
            latest[c] = bit
            mem = [2*c+bit]+mem[:7]
            if j>=start and c in affected and t<start+8:
                reached.setdefault(c,t-start)
        choice,own,full,compare = ask(w,t,policy,mem,wait,fit,p)
        assert choice==q[t],(w['seed'],arm,policy,t,choice,q[t])
        if diag is not None:
            assert compare==diag[t]
        wait.append(old.vote(w['votes'][t][choice])[0])
        values = dict(own=own,full=full,latest=latest)
        for r in names:
            assert len(detail[r][0])==8
            assert values[r]==[(detail[r][0][t//4]>>(2*(t%4)+c))&1 for c in (0,1)]
            scores[r][7] += wait[-1]
        for i,votes in enumerate(w['votes'][t]):
            c,_ = old.vote(votes)
            target = old.target(w,t,i,arm)
            if policy=='probe':
                ref[t,i] = int(own[c]!=target)
            for r in names:
                a = scores[r]
                wrong = int(values[r][c]!=target)
                a[0] += wrong
                if 0<=t-start<8:
                    a[1] += wrong
                    if len(affected)==1 and c not in affected:
                        a[3] += wrong
                    if t-start>=3:
                        a[2] += wrong
                        a[8] += int(wrong and not ref[t,i])
                        a[9] += int(not wrong and ref[t,i])
                        a[11 if reached else 10] += wrong
                        if c in affected and c not in reached:
                            a[12] += wrong
                            a[13] += 1
    for name,v in scores.items():
        v[4:7] = [len(affected)-len(reached),sum(reached.values()),len(reached)]
        assert detail[name][1]==v,(w['seed'],arm,policy,name,v,detail[name][1])
    return scores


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
            assert item['accept']==[(detail['own'][0][t//4]>>(2*(t%4)+c))&1 for c in (0,1)]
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
        qnew,own,_,_ = ask(w,t,'probe',mem,[z[2] for z in queue],fit,p)
        queue.append([t,qnew,*old.vote(w['votes'][t][qnew])])
        item = trace[t+1]
        assert digest([individual.state(),queue])==item['combined'] and item['accept']==own and item['q']==qnew
    assert demo['mismatch']==0


def audit(dest):
    r = json.loads((dest/'report.json').read_bytes())
    fit,seeds = r['fit'],r['seeds']
    assert seeds in ([222999],list(range(223000,223128)))
    p = old.scorer(fit)
    check_fit(fit,p)
    ws,rows = {},{}
    diag_counts = {a:[0]*4 for a in ARMS}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        for w in old.source.env.worlds(seeds):
            data = json.loads(next(f))
            assert data==old.source.extend(w)
            ws[w['seed']] = data
        for arm in ARMS:
            references = {s:{} for s in seeds}
            for policy in POLICIES:
                for s in seeds:
                    a,method,world,q,ans,detail,diag = json.loads(next(f))
                    assert (a,method,world)==(arm,policy,s)
                    scores = replay(ws[s],arm,policy,q,ans,detail,diag,fit,p,references[s])
                    if arm=='return' and s==seeds[0] and policy=='probe':
                        example = q,ans,detail
                    if diag:
                        for j,d in enumerate(diag):
                            for i in range(3):
                                diag_counts[arm][i] += int(d[i]!=q[j])
                            diag_counts[arm][3] += d[3]
                    for name,v in scores.items():
                        rows.setdefault(f'{arm}/{policy}/{name}',[]).append(v)
        assert not f.read()
    assert diag_counts==r['diag']
    totals = {k:np.sum(v,axis=0).tolist() for k,v in rows.items()}
    assert totals==r['totals']
    check_core(json.loads((dest/'core.json').read_bytes()),ws[seeds[0]],example,fit,p)
    samples = np.random.default_rng(1173).integers(len(seeds),size=(5000,len(seeds)))
    primary = {k[5:]:sum(np.array(rows[arm+k[4:]])[:,2] for arm in ARMS[2:]) for k in rows if k.startswith('keep/')}
    miss = {m:sum(totals[a+'/'+m][4] for a in ARMS[2:]) for m in primary}
    assert {m:int(v.sum()) for m,v in primary.items()}==r['primary'] and miss==r['miss']
    gates = dict(core=True,coverage=miss['probe/own']<=miss['alternate/own'],intervention=any(v[1] for v in diag_counts.values()))
    for m,v in primary.items():
        if m=='probe/own':
            continue
        d = primary['probe/own']-v
        ci = np.percentile(d[samples].mean(1),[2.5,97.5]).tolist()
        assert r['tests'][m]==dict(diff=int(d.sum()),wins=int((d<0).sum()),ties=int((d==0).sum()),ci=ci)
        if m in ('alternate/own','local/own','oldest/own','alternate/full','alternate/latest'):
            gates[m] = ci[1]<0
    for a,j in [('keep',0),('noise',1),('split',3),('unanimous',3)]:
        gates[a] = totals[a+'/probe/own'][j]<=totals[a+'/alternate/own'][j]
    assert gates==r['gates'] and r['passed']==(all(gates.values()) if len(seeds)>1 else None)
    print('audited',len(seeds)*60,'trajectories, 19968 rewards, 33 snapshots, 16 resumed actions')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
