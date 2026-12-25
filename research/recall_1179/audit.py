"""Independent scalar decisions, paired interventions and replay from the pending vote."""
import gzip
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import run1179 as run
import numpy as np
from journey import Person, Backbone, public_seed, record, world, encode

spec = importlib.util.spec_from_file_location('check1178', run.PRIOR/'audit.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
ARMS = ('stable','switch','return')
METHODS = ('gate','recent','equal','graph','continuous','frozen','legacy','frequency','random','given')


def probability(h,w):
    return [round(1e6/(1+math.exp(-w[7]*x-w[8]))) for x in h]


def select(state,order,w,mode):
    a,b,m = state
    p,r = probability(a,w),probability(b,w)
    if mode == 'equal':
        p = [x+y for x,y in zip(p,r)]
    elif mode == 'recent' or (mode != 'anchor' and m > 0):
        p = r
    def price(q):
        return sum(p[prior.E[x,y]] for x,y in itertools.combinations(q,2))
    return list(min(itertools.combinations(order,3),key=price))


def step(state,q,v,w):
    a,b,m = state
    p,r = probability(a,w),probability(b,w)
    replies = dict(zip(q,v))
    left = right = 1
    change = 0.
    for i,j in itertools.combinations(sorted(q),2):
        k = prior.E[i,j]
        x,y = p[k],r[k]
        if replies[i] != replies[j]:
            x,y = 1000000-x,1000000-y
        left *= x
        right *= y
        change += math.log(y)-math.log(x)
    if left == right:
        change = 0.
    return a,prior.update(b,replies,w,'graph'),max(-32,min(31,round(7*m/8+8*change)))


def code(state):
    return prior.encode_state(state[0]+state[1])+[state[2]]


def decode(row):
    a = [x/7.5-1 for x in row[:30]]
    return a[:15],a[15:],row[-1]


def replay(s,mode,event,fit):
    if mode not in ('gate','recent','equal'):
        return prior.replay(s,mode,event,fit)
    w = fit['graph']['weights']
    a = [1/15]*15
    for votes in s['reports'][:4]:
        a = prior.update(a,dict(enumerate(votes)),w,'graph')
    state = a,[1/15]*15,0
    qs,vs,counts = event[:3]
    for t,order in enumerate(s['order']):
        if mode == 'gate':
            assert event[3][t] == code(state), (s['seed'], s['arm'], t, event[3][t], code(state))
        q = select(state,order,w,mode)
        v = [s['reports'][t+4][k] for k in q]
        assert q == qs[t] and v == vs[t]
        state = step(state,q,v,w)
    if mode == 'gate':
        assert event[3][-1] == code(state)
    # T1178's fixed-order replay recomputes all 15 counters on these validated queries.
    forced = [q+[k for k in range(6) if k not in q] for q in qs]
    return prior.replay(dict(s,order=forced),'random',event[:3],fit)


def interventions(s,event,w):
    q0,v0,_,history = event
    start = s['cut']+(10 if s['arm']=='return' else 0)
    stop = start+(10 if s['arm']=='return' else 18)
    rows = {}
    for mode in ('gate','blank','anchor','recent'):
        state = decode(history[start])
        if mode == 'blank':
            state = [1/15]*15,state[1],state[2]
        wrong = dup = changed = extra = saved = 0
        for t in range(start,stop):
            q = select(state,s['order'][t],w,mode)
            v = [s['reports'][t+4][k] for k in q]
            state = step(state,q,v,w)
            if mode == 'gate':
                assert q==q0[t] and v==v0[t] and code(state)==history[t+1]
            err = sorted(v)[1]!=s['truth'][t]
            ref = sorted(v0[t])[1]!=s['truth'][t]
            wrong += err
            dup += len({s['groups'][t+4][k] for k in q})<3
            changed += set(q)!=set(q0[t])
            extra += err and not ref
            saved += ref and not err
        rows[mode] = [wrong,dup,changed,extra,saved]
        assert wrong-rows['gate'][0] == extra-saved
    c = s['cut']
    use = [z[-1]>0 for z in history[:-1]]
    rows['use'] = [sum(use[:c]),c,sum(use[c:c+10]),sum(use[c+10:c+20]),int(use[c+9]),
                   int(use[c+9] and not all(use[c+10:c+20])),sum(use),sum(a!=b for a,b in zip(use,use[1:]))]
    return rows


def digits(row):
    x = row[-1]+32
    return prior.digits(row[:30])+[x//16,(x%16)//4,x%4]


def read_state(p,loc):
    d = p.directions(loc).tolist()
    pairs = [4*x+y for x,y in zip(d[:60:2],d[1:60:2])]
    return decode(pairs+[16*d[60]+4*d[61]+d[62]-32]),d


def physical(s,arm,trace,w,event):
    seed = s['seed']
    scene = world(seed)
    keys = scene['keys']
    loc = [j for j in range(96) if j not in keys][:64]
    base = Backbone(public_seed(seed)) if arm=='core' else None
    q,hits,_,states = event
    assert len(trace)==42 and trace[22]['step']=='pending'
    assert trace[22]['proposal']==s['messages'][18] and trace[22]['query']==q[18]
    actual = s['initial'].copy()
    writes,peak = 0,0.
    for n,row in enumerate(trace):
        p = Person.restore(row['state'],row['sha256'],arm,seed,base)
        assert all(row[k]==v for k,v in record(p,scene,row['step']).items())
        if n>0:
            assert row['state']['gate']==trace[1]['state']['gate']
        if n>=3:
            u = n-3-int(n>=22)-int(n==41)
            allowed = set(loc if n==3 else loc[30:]) if n<41 else set(keys[8:])
            if n not in (3,22,41):
                t = u-1
                j,claim = s['messages'][t]
                assert row['step']=='message'+str(t) and row['answers']==hits[t] and row['query']==q[t]
                if sum(hits[t])>=2:
                    actual[j] = claim
                    allowed.add(keys[j])
            assert row['places'][:4]==actual and row['places'][4:8]==scene['values'][4:8]
            assert p.directions(loc).tolist()==digits(states[u])+[hits[18][0] if n==22 else 2]
            if arm=='core':
                delta = set(np.flatnonzero((p.places!=previous).any(1)))
                assert delta<=allowed
                writes += len(delta)
                peak = max(peak,float(np.linalg.norm(p.places.astype(float))))
        previous = p.places
    pending = trace[22]
    p = Person.restore(pending['state'],pending['sha256'],arm,seed,base)
    for t in range(18,36):
        mem,raw = read_state(p,loc)
        choice = select(mem,s['order'][t],w,'gate')
        if t==18:
            assert choice==pending['query']
        answers = [raw[-1] if k==0 and t==18 else s['reports'][t+4][a] for k,a in enumerate(choice)]
        new = digits(code(step(mem,choice,answers,w)))+[2]
        edits = {key:value for key,value,old in zip(loc,new,raw) if value!=old}
        if edits:
            p.lesson(list(edits),list(edits.values()))
        j,claim = pending['proposal'] if t==18 else s['messages'][t]
        if sum(answers)>=2:
            p.lesson([keys[j]],[claim])
        ref = trace[t+5]
        assert choice==ref['query'] and answers==ref['answers'] and p.state()==ref['state']
        assert p.directions(keys).tolist()==ref['places']
    p.lesson(keys[8:],scene['values'][8:])
    assert all(trace[-1][k]==v for k,v in record(p,scene,'continue').items())
    def novel(r):
        return sum(x==y[3] for x,y in zip(r['rules'][96:],scene['novel']))
    return dict(novel=novel(trace[1]),retained=novel(trace[-1]),continued=sum(a==b for a,b in zip(trace[-1]['places'][8:],scene['values'][8:])),
                personal=trace[-1]['parameter_bytes'],snapshot=len(encode(pending)),resumed=18,
                changed=writes if arm=='core' else None,peak_norm=peak if arm=='core' else None)


def audit(dest):
    r = json.loads((dest/'report.json').read_bytes())
    seeds = r['seeds']
    n = len(seeds)
    assert seeds in ([234999],list(range(235000,235128)))
    fit = json.loads(run.FIT.read_bytes())['fit']
    w = fit['graph']['weights']
    assert r['weights']==w
    core = json.loads((dest/'core.json').read_bytes())
    rows,proof,prefix,branches = {},{},{},{}
    with gzip.open(dest/'events.jsonl.gz','rt') as stream:
        for arm in ARMS:
            for seed in seeds:
                run.guard()
                s,results = json.loads(next(stream))
                assert s==run.old.scene(seed,arm) and set(results)==set(METHODS)
                assert 8<=s['cut']<=16 and sum(s['truth'])==18
                for m,event in results.items():
                    z = replay(s,m,event,fit)
                    rows.setdefault(arm+'/'+m,[]).append(z)
                    for ref,stop in [('stable',s['cut']),('switch',s['cut']+10)]:
                        partial = event[0][:stop+1],event[1][:stop],event[3][:stop+1] if m=='gate' else None
                        if arm==ref:
                            prefix[seed,m,ref] = partial
                        elif ARMS.index(arm)>ARMS.index(ref) and m!='given':
                            assert prefix[seed,m,ref]==partial
                for name,values in interventions(s,results['gate'],w).items():
                    branches.setdefault(arm+'/'+name,[]).append(values)
                if seed==seeds[0] and arm=='return':
                    for mode in ('core','gate_table'):
                        proof[mode] = physical(s,mode,core[mode],w,results['gate'])
                    for a,b in zip(core['core'][3:],core['gate_table'][3:]):
                        assert a['rules']==b['rules'] and a['places'][:8]==b['places'][:8]
        assert not stream.read()
    totals = {k:list(map(sum,zip(*v))) for k,v in rows.items()}
    assert totals==r['totals'] and r['primary']=={k:v[2] for k,v in totals.items()}
    draws = np.random.default_rng(1179).integers(n,size=(5000,n))
    def paired(a,b,col):
        diff = np.array([x[col]-y[col] for x,y in zip(a,b)])
        return dict(diff=int(sum(diff)),wins=int((diff<0).sum()),ties=int((diff==0).sum()),
                    ci=np.quantile(diff[draws].mean(1),[.025,.975]).tolist())
    tests = {key:paired(rows[key.split('/')[0]+'/gate'],v,2) for key,v in rows.items() if not key.endswith('/gate')}
    assert tests==r['tests']
    gates = {m:tests['switch/'+m]['ci'][1]<0 for m in ('random','frozen','recent','frequency','equal','graph')}
    a,b = totals['switch/gate'],totals['switch/graph']
    gates.update(wrong=a[0]<b[0],miss=a[1]<b[1])
    for arm in ('stable','return'):
        gates[arm] = totals[arm+'/gate'][2]<=totals[arm+'/graph'][2]
    assert gates==r['gates'] and r['passed']==(all(gates.values()) if n>1 else None)
    effect = {k:paired(v,branches[k.split('/')[0]+'/gate'],0) for k,v in branches.items() if not k.endswith('/use')}
    for arm,ref,col in [('return','switch',3),('switch','stable',2),('return','stable',3)]:
        effect[arm+'-'+ref] = paired(branches[arm+'/use'],branches[ref+'/use'],col)
    checks = dict(fewer_recent=effect['return-switch']['ci'][1]<0,old_useful=effect['return/blank']['ci'][0]>0,
                  core=all(v['novel']==v['retained']==32 and v['continued']==2 for v in proof.values()))
    result = dict(physical=proof,checks=checks,overall=all(checks.values()) and r['passed'] if n>1 else None,
                  effects=effect,branches=branches,totals={k:list(map(sum,zip(*v))) for k,v in branches.items()})
    path = dest/'intervention.json'
    if path.exists():
        assert json.loads(path.read_bytes())==result
    else:
        run.old.prev.save(path,result)
    print('verified',n*30,'trajectories and two restarts',proof,checks)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
