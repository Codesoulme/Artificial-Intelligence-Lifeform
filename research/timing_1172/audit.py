"""T1172 scalar audit and independent Core continuation from a mid-run snapshot."""
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'duration_1171'))
import run1171 as source
import numpy as np
from person import Backbone, Person, public_seed, digest

NAMES = ('full','own','untimed','timing','table','latest','bayes')
ARMS = ('keep','noise','split','unanimous','both','return')


def vote(v):
    return int(len(set(v))>1),sorted(v)[1]


def issue(w,t,mode):
    j = w['order'][t]
    if mode=='alternate':
        for a in range(4):
            addr = (j+a)%4
            if vote(w['votes'][t][addr])[0]==t%2:
                return addr
    return j


def target(w,t,i,arm):
    c,m = vote(w['votes'][t][i])
    age = t-w['cut']
    change = arm=='both' or (arm=='return' and age<5) or (arm=='split' and c==1) or (arm=='unanimous' and c==0)
    if arm.endswith(('3','7')):
        change = age<int(arm[-1]) and (arm.startswith('pulse') or c==int(arm.startswith('split')))
    return int((m==w['keep'][t][i]) ^ (age>=0 and change))


def vector(memory,c):
    result = [2*c-1]+[0]*16
    counts = [0,0]
    for age,symbol in enumerate(memory):
        side = symbol//2 ^ c
        if counts[side]<4:
            i = 1+4*side+counts[side]
            result[i] = 1 if symbol&1 else -1
            result[8+i] = 8-age
            counts[side] += 1
    return tuple(result)


def key(v):
    return bytes(x%256 for x in v).hex()


def scorer(fit):
    @lru_cache(maxsize=16000)
    def probability(name,v):
        w,b,r,d = fit[name]['weights']
        active = [(i,z if i<9 else z/8) for i,z in enumerate(v) if z and not (
            (name=='own' and (5<=i<=8 or i>=13)) or (name=='untimed' and i>=9) or (name=='timing' and 5<=i<=8))]
        score = d[0]
        for j,coef in enumerate(r):
            score += coef*math.tanh(b[j]+sum(x*w[i][j] for i,x in active))
        return 1/(1+math.exp(-score))
    return probability


def check_fit(fit,p):
    arms = ['keep','split','unanimous','both','pulse3','pulse7','split3','unanimous7']
    queries,kinds,labels = [],[],[]
    values = {}
    for i,w in enumerate(source.env.worlds(range(220000,220768))):
        w = source.extend(w)
        q,k,y = [],[],[]
        for t in range(32):
            j = issue(w,t,'alternate')
            q.append(j)
            k.append(vote(w['votes'][t][j])[0])
            y.append(target(w,t,j,arms[i%8]))
            hist = [2*k[u]+y[u] for u in range(t-3,max(-1,t-11),-1)]
            v = vector(hist,k[t])
            values.setdefault(v,[0,0])[y[t]] += 1
        queries.append(q);kinds.append(k);labels.append(y)
    assert fit['probes']==digest([queries,kinds,labels])
    assert {key(v):a for v,a in values.items()}==fit['table']
    assert fit['bayes']==[.03,.05]
    for m in NAMES[:4]:
        model = fit[m]
        w,_,r,_ = model['weights']
        assert model['gradient']<1e-7 and model['bytes']==305*8
        loss = 0.
        for v,(a,b) in values.items():
            pr = p(m,v)
            loss -= a*math.log1p(-pr)+b*math.log(pr)
        penalty = .00005*(sum(x*x for row in w for x in row)+sum(x*x for x in r))
        assert abs(loss/24576+penalty-model['loss'][1])<1e-10


def replay(w,mode,arm,q,ans,packed,fit,p,probes):
    assert len(q)==32 and len(ans)==29 and len(packed)==7 and all(len(x)==8 for x in packed)
    cut = w['cut']
    start = cut+{'return':5,'noise':3}.get(arm,0)
    score = {m:[0]*9 for m in NAMES}
    sizes = [0]*4
    hist,seen = [],set()
    latest,prev,belief = [1,1],[None,None],[.5,.5]
    hazard,err = fit['bayes']
    for t in range(32):
        assert q[t]==issue(w,t,mode)
        if t>=3:
            j = t-3
            c = vote(w['votes'][j][q[j]])[0]
            hit = target(w,j,q[j],arm)^int(arm=='noise' and j==cut)
            assert ans[j]==hit
            if hit!=target(w,j,q[j],'both' if arm=='return' else 'keep'):
                seen.add(c)
            latest[c] = hit
            hist = [2*c+hit]+hist[:7]
            u = belief[c]
            if prev[c] is not None:
                for _ in range(j-prev[c]):
                    u = (1-hazard)*u+hazard*(1-u)
            like = 1-err if hit else err
            belief[c] = u*like/(u*like+(1-u)*(1-like))
            prev[c] = j
        actions = []
        swapped = hist.copy()
        for j in range(len(hist)-1):
            if hist[j]//2!=hist[j+1]//2:
                swapped[j:j+2] = [hist[j+1],hist[j]]
                break
        for c in (0,1):
            v = vector(hist,c)
            pair = fit['table'].get(key(v))
            probes['unseen'] += int(pair is None)
            tab = pair[1]>=pair[0] if pair else v[1]>=0
            choice = [int(p(m,v)>=.5) for m in NAMES[:4]]+[int(tab),latest[c],int(belief[c]>=.5)]
            assert choice==[(a[t//4]>>(2*(t%4)+c))&1 for a in packed]
            actions.append(choice)
            reverse = [a if a//2==c else a^1 for a in hist]
            for study,intervention in [('other',reverse),('order',swapped)]:
                a = probes[study]
                a[0] += int(intervention!=hist)
                z = p('full',vector(intervention,c))
                a[1] += int((z>=.5)!=choice[0])
                a[2] = max(a[2],abs(z-p('full',v)))
        for i,votes in enumerate(w['votes'][t]):
            c = vote(votes)[0]
            outcome = target(w,t,i,arm)
            error = [int(x!=outcome) for x in actions[c]]
            group = 0 if not seen else 2 if c in seen else 1
            unchanged = (arm=='split' and c==0) or (arm=='unanimous' and c==1)
            inside = start<=t<start+8
            if inside:
                sizes[group] += 1
                sizes[3] += int(unchanged)
            for m,bad in zip(NAMES,error):
                a = score[m]
                a[0] += bad
                if inside:
                    a[1] += bad
                    a[2+group] += bad
                    a[5 if unchanged else 6] += bad
                    a[7] += int(bad and not error[0])
                    a[8] += int(not bad and error[0])
    return score,sizes


def audit_core(demo,world,ref,p):
    q,ans,packed = ref
    seed,keys,trace = demo['seed'],demo['keys'],demo['trace']
    assert seed==world['seed'] and len(trace)==33 and len(set(keys))==14
    backbone = Backbone(public_seed(seed))
    memory = []
    errors = mismatch = 0
    for u,item in enumerate(trace):
        individual = Person.restore(item['state'],item['sha'],'core',seed,backbone)
        stored = individual.directions(keys).tolist()
        assert stored[10:]==[2,3,2,3]
        actual = stored[:stored[8]*4+stored[9]]
        if u==0:
            assert stored[:10]==[0]*10
        else:
            t = u-1
            if t>=3:
                j = t-3
                c = vote(world['votes'][j][q[j]])[0]
                memory = [2*c+ans[j]]+memory[:7]
            assert actual==item['memory']
            errors += int(actual!=memory)
            assert set(np.flatnonzero((previous!=individual.places).any(1))) <= set(keys[:10])
            decisions = [p('full',vector(actual,c))>=.5 for c in (0,1)]
            assert decisions==item['accept']
            for i,votes in enumerate(world['votes'][t]):
                c,m = vote(votes)
                expected = (packed[0][t//4]>>(2*(t%4)+c))&1
                assert item['answers'][i]==(m if decisions[c] else 1-m)
                mismatch += int(expected!=decisions[c])
        previous = individual.places
    assert errors==demo['errors'] and mismatch==demo['mismatch']
    mid = trace[16]
    person = Person.restore(mid['state'],mid['sha'],'core',seed,backbone)
    for t in range(16,32):
        j = t-3
        c = vote(world['votes'][j][q[j]])[0]
        before = person.directions(keys[:10]).tolist()
        person.lesson(keys[:10],[2*c+ans[j]]+before[:7]+[2,0])
        assert digest(person.state())==trace[t+1]['sha']
        after = person.directions(keys[:8]).tolist()
        assert [p('full',vector(after,i))>=.5 for i in (0,1)]==trace[t+1]['accept']


def audit(dest):
    r = json.loads((dest/'report.json').read_bytes())
    fit,seeds = r['fit'],r['seeds']
    assert seeds in ([220999],list(range(221000,221128))) and list(NAMES)==r['methods']
    p = scorer(fit)
    check_fit(fit,p)
    groups = [a+'/'+b for a in ('alternate','random') for b in ARMS]
    totals = {k:{m:[0]*9 for m in NAMES} for k in groups}
    probes = {k:dict(other=[0,0,0.],order=[0,0,0.],unseen=0) for k in groups}
    sizes = {k:[0]*4 for k in groups}
    primary = {a:np.zeros((len(seeds),7),int) for a in ('alternate','random')}
    waiting = {(k,s) for k in groups for s in seeds}
    ws = {}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        for w in source.env.worlds(seeds):
            v = json.loads(next(f))
            assert v==source.extend(w)
            ws[v['seed']] = v
        for line in f:
            key,s,q,ans,packed,scores = json.loads(line)
            waiting.remove((key,s))
            mode,branch = key.split('/')
            calculated,counts = replay(ws[s],mode,branch,q,ans,packed,fit,p,probes[key])
            assert scores==calculated,(key,s,calculated,scores)
            sizes[key] = [x+y for x,y in zip(sizes[key],counts)]
            for i,m in enumerate(NAMES):
                totals[key][m] = [x+y for x,y in zip(totals[key][m],scores[m])]
                if branch in ('both','return'):
                    primary[mode][seeds.index(s),i] += sum(scores[m][3:5])
            if key=='alternate/return' and s==seeds[0]:
                ref = q,ans,packed
    assert not waiting and totals==r['totals'] and sizes==r['sizes']
    for key,data in probes.items():
        assert data['unseen']==r['probes'][key]['unseen']
        for study in ('other','order'):
            assert data[study][:2]==r['probes'][key][study][:2]
            assert abs(data[study][2]-r['probes'][key][study][2])<1e-10
    demo = json.loads((dest/'core.json').read_bytes())
    audit_core(demo,ws[seeds[0]],ref,p)
    gates = {'core':demo['errors']==demo['mismatch']==0}
    samples = np.random.default_rng(1172).integers(len(seeds),size=(5000,len(seeds)))
    for mode,a in primary.items():
        assert r['primary'][mode]==dict(zip(NAMES,a.sum(0).tolist()))
        for i,m in enumerate(NAMES[1:],1):
            diff = a[:,0]-a[:,i]
            ci = np.percentile(diff[samples].mean(1),[2.5,97.5]).tolist()
            assert r['tests'][mode+'/'+m]==dict(diff=int(diff.sum()),ci=ci,wins=int((diff<0).sum()),ties=int((diff==0).sum()))
            if mode=='alternate':
                gates['less/'+m] = ci[1]<0
    for branch,i in [('keep',0),('noise',1),('split',5),('unanimous',5)]:
        z = totals['alternate/'+branch]
        gates[branch] = z['full'][i]<=z['own'][i]
    for study in ('order','other'):
        gates[study] = any(probes['alternate/'+b][study][1]>0 for b in ARMS)
    assert gates==r['gates'] and r['passed']==(all(gates.values()) if len(seeds)>1 else None)
    print('replayed',len(seeds)*84,'trajectories, 33 Core snapshots and 16 continuation steps')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
