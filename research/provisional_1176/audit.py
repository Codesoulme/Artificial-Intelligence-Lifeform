"""Scalar policy checks, unscaled forward/backward validation and physical row interventions."""
from functools import lru_cache
import gzip
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'timing_1172'
spec = importlib.util.spec_from_file_location('prior_checks',PRIOR/'audit.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
import numpy as np
from person import Backbone, Person, public_seed, digest

KEYS = [15,37,72,79,88,93,12,28,54,66,8,19,46,58]
ARMS = (*old.ARMS,'double')
NAMES = ['joint','local','pair','twice','erase','posterior','own','full','latest']
EMPTY = [2,2,0,0]+[0]*6


def action(w,t,history):
    age = [min(10,1+history[::-1].index(c)) if c in history else 10 for c in (0,1)]
    return max(((w['order'][t]+d)%4 for d in range(4)),key=lambda j:age[old.vote(w['votes'][t][j])[0]])


def sample(w,arm):
    q,k,h = [],[],[]
    for t in range(32):
        a = action(w,t,k)
        q.append(a)
        k.append(old.vote(w['votes'][t][a])[0])
        bit = old.target(w,t,a,'keep' if arm=='double' else arm)
        if arm in ('noise','double') and t-w['cut'] in ([0] if arm=='noise' else [0,1]):
            bit ^= 1
        h.append(bit)
    return q,k,h


def train_check(fit):
    previous = json.loads((PRIOR/'results/report.json').read_bytes())['fit']
    assert fit['net']=={m:previous[m] for m in ('own','full')}
    arms = ['keep','split','unanimous','both','pulse3','pulse7','split3','unanimous7']
    triples = [sample(old.source.extend(w),arms[i%8]) for i,w in enumerate(old.source.env.worlds(range(228000,228768)))]
    q,k,h = [np.array(a) for a in zip(*triples)]
    assert digest([q.tolist(),k.tolist(),h.tolist()])==fit['probes']
    assert fit['labels']==k.size and fit['unselected']==3*k.size
    flip,error = [.91,.03,.03,.03],[.1,.1]
    assert len(fit['trace'])==25
    for target in fit['trace']:
        # Unnormalized prefix/suffix likelihoods, divided once by the full sequence probability.
        np.testing.assert_allclose(flip+error,target[0]+target[1],atol=1e-10,rtol=0)
        mat = np.array([[flip[i^j] for j in range(4)] for i in range(4)])
        wrong = np.stack([((s>>k)&1)!=h for s in range(4)],axis=2)
        rates = np.array(error)[k]
        obs = np.where(wrong,rates[...,None],1-rates[...,None]).transpose(1,0,2)
        alpha = [obs[0]/4]
        for emission in obs[1:]:
            alpha.append((alpha[-1]@mat)*emission)
        beta = [np.ones_like(alpha[0])]
        for emission in obs[:0:-1]:
            beta.append((beta[-1]*emission)@mat.T)
        beta = np.array(beta[::-1])
        evidence = alpha[-1].sum(1)
        assert abs(np.log(evidence).sum()-target[2])<1e-7
        post = (alpha*beta/evidence[None,:,None]).transpose(1,0,2)
        errors = (post*wrong).sum(2)
        error = [float(errors[k==c].mean()) for c in (0,1)]
        before = np.array(alpha[:-1]).reshape(-1,4)
        after = (beta[1:]*obs[1:]/evidence[None,:,None]).reshape(-1,4)
        count = (before.T@after)*mat
        flip = [sum(count[s,s^d] for s in range(4))/(31*len(k)) for d in range(4)]


def posterior(fit):
    change,noise,_ = fit['trace'][-1]
    @lru_cache(None)
    def read(mem):
        weight = [1.]*4
        for symbol in reversed(mem):
            c,v = divmod(symbol,2)
            weight = [sum(weight[s]*change[s^j] for s in range(4))*(1-noise[c] if ((j>>c)&1)==v else noise[c]) for j in range(4)]
        return [(weight[1]+weight[3])/sum(weight),(weight[2]+weight[3])/sum(weight)]
    return read


def revise(x,mem,mode,prob):
    current = x[:2]
    pending = set() if mode=='erase' else {c for c in (0,1) if x[2+c]}
    stats = [0]*8
    c,v = divmod(mem[0],2)
    requests = {}
    if current[c]==2:
        current[c] = v
        stats[0] += 1
    elif current[c]==v:
        stats[2] += int(c in pending)
        pending.discard(c)
    else:
        if c in pending:
            requests[c] = 0
        else:
            stats[1] += 1
        pending.add(c)
        if mode not in ('local','twice') and len(pending)==2 and len(mem)>1 and mem[1]//2==1-c:
            requests.setdefault(c,1)
            requests[1-c] = 1
        for z,why in requests.items():
            stats[3+why] += 1
            confidence = prob[z] if current[z]==0 else 1-prob[z]
            if mode in ('twice','pair') or confidence>.5+1e-12:
                pending.remove(z)
                current[z] = 1-current[z]
                stats[5+why] += 1
            else:
                stats[7] += 1
    return current+[int(z in pending) for z in (0,1)]+(mem+[0]*6)[:6],stats


def replay(w,arm,event,p,prob,stable,paired):
    label,s,q,ans,details,trace = event
    issued,sel,h = sample(w,arm)
    assert (arm,w['seed'],issued,h[:29])==(label,s,q,ans) and len(trace)==32 and set(details)==set(NAMES)
    states = {m:EMPTY.copy() for m in NAMES[:5]}
    scores = {m:[0]*16 for m in NAMES}
    start = w['cut']+{'double':3,'noise':3,'return':5}.get(arm,0)
    mem,latest = [],[1,1]
    for t in range(32):
        if t>=3:
            c,v = sel[t-3],h[t-3]
            latest[c] = v
            mem = [2*c+v]+mem[:7]
        pr = prob(tuple(mem[:6]))
        choices = {'posterior':[int(x>=.5-1e-12) for x in pr],'latest':latest}
        for m,x in states.items():
            if mem:
                states[m],events = revise(x,mem,m,pr)
                for z,v in enumerate(events):
                    scores[m][7+z] += v
            choices[m] = [int(v!=0) for v in states[m][:2]]
        for m in ('own','full'):
            choices[m] = [int(p(m,old.vector(mem,c))>=.5) for c in (0,1)]
        assert states['joint']==trace[t]
        if arm in ('noise','both','double') and t<=w['cut']+3+int(arm!='noise'):
            assert paired.setdefault(t,trace[t])==trace[t]
        for m,bits in choices.items():
            assert bits==[(details[m][0][t//4]>>(2*(t%4)+c))&1 for c in (0,1)],(arm,s,m,t,bits)
            if arm=='keep':
                stable[m,t] = bits.copy()
            for j,v in enumerate(w['votes'][t]):
                c = old.vote(v)[0]
                err = bits[c]!=old.target(w,t,j,'keep' if arm=='double' else arm)
                z = scores[m]
                z[0] += err
                if 0<=t-start<8:
                    z[1] += err
                    z[2] += err and t-start>=3
                    z[3] += err and arm in ('split','unanimous') and c!=int(arm=='split')
                    if stable[m,t][c]!=bits[c]:
                        z[4 if err else 5] += 1
                        z[6] += 1
    for m,x in states.items():
        scores[m][15] = sum(x[2:4])
    for m,z in scores.items():
        assert z==details[m][1],(arm,s,m,z,details[m][1])
    return scores


def physical(demo,w,arm,event,prob,backbone):
    _,seed,queries,hits,details,states = event
    trace = demo['trace']
    assert seed==demo['seed'] and len(trace)==33 and demo['mismatch']==0
    def restore(u):
        item = trace[u]
        return Person.restore(item['state'],item['sha'],'core',seed,backbone)
    queue,old_rows = [],EMPTY
    changed = []
    for u,item in enumerate(trace):
        person = restore(u)
        rows = person.directions(KEYS).tolist()
        assert rows[10:]==[2,3,2,3]
        if u:
            t = u-1
            receipt = None
            if t>=3:
                j,a,c,v = queue.pop(0)
                receipt = [j,a,c,hits[j]]
            assert receipt==item['receipt'] and item['q']==queries[t]
            assert rows==item['rows'] and rows[:10]==states[t]
            delta = [z for z in range(10) if old_rows[z]!=rows[z]]
            changed.append(delta)
            assert delta==item['changed']
            assert set(np.flatnonzero((person.places!=prev).any(1)))=={KEYS[z] for z in delta}
            assert np.array_equal(person.gate,gate)
            assert item['answers']==[m^int(rows[c]==0) for c,m in map(old.vote,w['votes'][t])]
            queue.append([t,queries[t],*old.vote(w['votes'][t][queries[t]])])
        else:
            assert rows[:10]==EMPTY
            gate = person.gate
        assert queue==item['queue'] and digest([person.state(),queue])==item['combined']
        prev,old_rows = person.places,rows[:10]
    def continue_from(u,erase):
        person = restore(u)
        queue = trace[u]['queue'].copy()
        if erase:
            x = person.directions(KEYS).tolist()
            keys = [KEYS[j] for j in (2,3) if x[j]]
            assert keys
            person.lesson(keys,[0]*len(keys))
            assert person.directions(KEYS).tolist()==x[:2]+[0,0]+x[4:]
        diffs,delta = 0,0
        for t in range(u,32):
            j,a,c,v = queue.pop(0)
            assert j==t-3
            bit = old.target(w,j,a,'keep' if arm=='double' else arm)
            bit ^= int(arm in ('noise','double') and 0<=j-w['cut']<=int(arm=='double'))
            x = person.directions(KEYS).tolist()
            mem = [2*c+bit]+x[4:4+min(5,t-3)]
            target,_ = revise(x,mem,'joint',prob(tuple(mem)))
            modified = [z for z,val in enumerate(target) if x[z]!=val]
            if modified:
                person.lesson([KEYS[z] for z in modified],[target[z] for z in modified])
            y = person.directions(KEYS).tolist()
            assert y==target+[2,3,2,3]
            recent = [v//2 for v in mem[::-1]]+[e[2] for e in queue]
            a = action(w,t,recent)
            queue.append([t,a,*old.vote(w['votes'][t][a])])
            assert queries[t]==a
            answers = [m^int(y[c]==0) for c,m in map(old.vote,w['votes'][t])]
            if not erase:
                assert answers==trace[t+1]['answers'] and digest([person.state(),queue])==trace[t+1]['combined']
            for z,(v,base) in enumerate(zip(answers,trace[t+1]['answers'])):
                if v!=base:
                    truth = old.target(w,t,z,'keep' if arm=='double' else arm)
                    direction = old.vote(w['votes'][t][z])[1]^int(not truth)
                    diffs += 1
                    delta += 1 if v!=direction else -1
        return [diffs,delta]
    assert continue_from(16,False)==[0,0]
    u = next((i for i in range(8,25) if any(trace[i]['rows'][2:4])),None)
    intervention = continue_from(u,True) if u is not None else None
    return dict(snapshot=u,erase=intervention,changed_rows=sum(map(len,changed)),anchor_writes=sum(i<2 for row in changed for i in row))


def audit(dest):
    r = json.loads((dest/'report.json').read_bytes())
    seeds = r['seeds']
    assert seeds in ([228999],list(range(229000,229128)))
    fit = r['fit']
    train_check(fit)
    p,prob = old.scorer(fit['net']),posterior(fit)
    ws,rows,experiments = {},{},{}
    stable,paired = [{s:{} for s in seeds} for _ in range(2)]
    core = json.loads((dest/'core.json').read_bytes())
    assert len({v['trace'][0]['combined'] for v in core.values()})==1
    backbone = Backbone(public_seed(seeds[0]))
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        for w in old.source.env.worlds(seeds):
            v = json.loads(next(f))
            assert v==old.source.extend(w)
            ws[w['seed']] = v
        for arm in ARMS:
            for s in seeds:
                event = json.loads(next(f))
                scores = replay(ws[s],arm,event,p,prob,stable[s],paired[s])
                if s==seeds[0]:
                    experiments[arm] = physical(core[arm],ws[s],arm,event,prob,backbone)
                for m,v in scores.items():
                    rows.setdefault(arm+'/'+m,[]).append(v)
        assert not f.read()
    totals = {k:np.sum(v,axis=0).tolist() for k,v in rows.items()}
    assert totals==r['totals']
    primary = {m:sum(np.array(rows[b+'/'+m])[:,2] for b in old.ARMS[2:]) for m in NAMES}
    assert {m:int(z.sum()) for m,z in primary.items()}==r['primary']
    draws = np.random.default_rng(1176).integers(len(seeds),size=(5000,len(seeds)))
    gates = dict(core=True)
    for m in NAMES[1:]:
        diff = primary['joint']-primary[m]
        ci = np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist()
        assert r['tests'][m]==dict(diff=int(diff.sum()),ci=ci,wins=int((diff<0).sum()),ties=int((diff==0).sum()))
        if m in ['twice','pair','posterior','own','full','latest']:
            gates[m] = ci[1]<0
    for b,j in [('keep',0),('noise',1),('double',1),('split',3),('unanimous',3)]:
        gates[b] = totals[b+'/joint'][j]<=totals[b+'/own'][j]
    assert gates==r['gates'] and r['passed']==(all(gates.values()) if len(seeds)>1 else None)
    raw = (json.dumps(experiments,indent=2,sort_keys=True)+'\n').encode()
    path = dest/'intervention.json'
    if path.exists():
        assert path.read_bytes()==raw
    else:
        path.write_bytes(raw)
    print('verified',len(seeds)*63,'trajectories, EM, seven restarts',experiments)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
