"""T1177: learn shared-error structure from unlabelled answers, then revisit a persistent individual."""
import argparse
import gzip
import hashlib
import itertools as it
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = ROOT/'core/journey'
if not CORE.is_dir():
    CORE = ROOT/'github_core/core/journey'
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
sys.path.insert(0,str(CORE))
import numpy as np
from journey import Backbone, Person, public_seed, world, record, digest, encode

PAIRS = list(it.combinations(range(6),2))
PAIR = {x:i for i,x in enumerate(PAIRS)}
ARMS = ('stable','switch','independent','common')
METHODS = ('learn','freeze','shuffle','random','frequency','given')
COLUMNS = ('wrong','miss','errors','duplicate','after','after_duplicate','memory','end','checks','correct_pairs')


def guard():
    if any((p/'STOP').exists() for p in (HERE,ROOT,ROOT/'research')):
        raise RuntimeError('STOP')


def indices(group):
    return [PAIR[tuple(sorted(edge))] for edge in it.combinations(group,2)]


def groups(rng):
    return (rng.permutation(6)//2).tolist()


def scene(seed,arm):
    src = world(seed)
    rng = np.random.default_rng(1177000+seed)
    g = groups(rng)
    while True:
        new = groups(rng)
        if all(new[i]!=new[j] for i,j in PAIRS if g[i]==g[j]):
            break
    order = [rng.permutation(6).tolist() for _ in range(12)]
    perm = rng.permutation(6).tolist()
    proposed = [(j,int(v)) for j in range(4) for v in rng.permutation([x for x in range(4) if x!=src['values'][j]])]
    rng.shuffle(proposed)
    signs = rng.integers(2,size=4).tolist()+rng.permutation([0,1]*6).tolist()
    shared = (rng.random((16,6))<.2).astype(int)
    local = (rng.random((16,6))<.03).astype(int)
    reports,structure = [],[]
    for t,yes in enumerate(signs):
        grp = (new if arm=='switch' and t>=10 else list(range(6)) if arm=='independent'
               else [0]*6 if arm=='common' else g)
        reports.append((yes^shared[t,grp]^local[t]).tolist())
        structure.append(grp)
    return dict(seed=seed,arm=arm,order=order,perm=perm,proposals=[list(x) for x in proposed],
                start=src['values'][:4],reports=reports,structure=structure,signs=signs[4:])


def logged(s,flip=False):
    observations = []
    for t,report in enumerate(s['reports']):
        chosen = range(6) if t<4 else s['order'][t-4][:3]
        reply = [v^int(flip and j not in chosen) for j,v in enumerate(report)]
        observations.append([int(reply[i]==reply[j]) if i in chosen and j in chosen else -1 for i,j in PAIRS])
    return observations


def fit_model():
    data = []
    for seed in range(230000,230512):
        if seed%64==0:
            guard()
        s = scene(seed,'stable')
        row = logged(s)
        assert row==logged(s,True)
        data.append(row)
    arr = np.asarray(data,np.int8).transpose(1,0,2).reshape(16,2,-1)
    mono = list(it.combinations_with_replacement(range(4),4))
    candidates = np.array([a+b for a in mono for b in mono if all(a[j]<=j<=b[j] for j in range(4))],np.int8)
    losses,counts = [],[]
    for i in range(0,len(candidates),16):
        guard()
        rules = candidates[i:i+16]
        state = np.ones((len(rules),2,arr.shape[2]),np.int8)
        freq = np.zeros((len(rules),2,4,2),int)
        batch = np.arange(len(rules))[:,None,None]
        offset = np.arange(len(rules)*2).reshape(-1,2,1)*8
        for obs in arr:
            valid = obs>=0
            bins = offset+state*2+obs
            freq += np.bincount(bins[:,valid].ravel(),minlength=freq.size).reshape(freq.shape)
            state = np.where(valid,rules[batch,state+4*obs],state)
        rates = (1+freq[:,0,:,1])/(2+freq[:,0].sum(2))
        losses.extend((freq[:,1,:,0]*rates**2+freq[:,1,:,1]*(1-rates)**2).sum(1).tolist())
        counts.extend(freq.tolist())
    winner = int(np.argmin(losses))
    f = np.array(counts[winner])
    assert np.all(f.sum((1,2))==256*96)
    return dict(rule=candidates[winner].tolist(),counts=counts[winner],rates=((1+f[0,:,1])/(2+f[0].sum(1))).tolist(),
                winner=winner,candidates=len(losses),losses=losses,log_digest=digest(data),unused=512*12*3)


def observe(state,packets,rule):
    updated = state.copy()
    for (i,v),(j,u) in it.combinations(packets,2):
        a = PAIR[tuple(sorted((i,j)))]
        updated[a] = rule[state[a]+4*int(v==u)]
    return updated


def choose(cost,order):
    return list(min(it.combinations(order,3),key=lambda g:sum(sorted(cost[i] for i in indices(g)))))


def decide(method,state,fit,order,counts=None,perm=None,grp=None):
    if method=='random':
        return order[:3]
    if method=='given':
        cost = [int(grp[i]==grp[j]) for i,j in PAIRS]
    elif method=='frequency':
        cost = [(1+a)/(2+b) for a,b in counts]
    else:
        cost = [fit['rates'][j] for j in state]
        if method=='shuffle':
            cost = [cost[PAIR[tuple(sorted((perm[i],perm[j])))]] for i,j in PAIRS]
    return choose(cost,order)


def run_policy(s,fit,method):
    state = [1]*15
    counts = [[0,0] for _ in PAIRS]
    values = s['start'].copy()
    events = []
    for t,answers in enumerate(s['reports']):
        if t<4:
            query = list(range(6))
        else:
            query = decide(method,state,fit,s['order'][t-4],counts,s['perm'],s['structure'][t] if method=='given' else None)
        packets = [[j,answers[j]] for j in query]
        if t<4 or method!='freeze':
            state = observe(state,packets,fit['rule'])
        for (i,v),(j,u) in it.combinations(packets,2):
            ix = PAIR[tuple(sorted((i,j)))]
            counts[ix][0] += int(v==u)
            counts[ix][1] += 1
        if t<4:
            continue
        j,claim = s['proposals'][t-4]
        assert claim!=values[j]
        accept = int(sum(v for i,v in packets)>=2)
        if accept:
            values[j] = claim
        events.append([query,[v for i,v in packets],accept,state,values.copy()])
    return events


def score(s,events):
    expected = s['start'].copy()
    result = [0]*len(COLUMNS)
    result[8] = 24
    for t,(q,h,a,state,values) in enumerate(events):
        grp = s['structure'][t+4]
        correct = s['signs'][t]
        j,claim = s['proposals'][t]
        if correct:
            expected[j] = claim
        duplicate = int(len({grp[i] for i in q})<3)
        result[0] += a>correct
        result[1] += a<correct
        result[2] += a!=correct
        result[3] += duplicate
        result[4] += (t>=6 and a!=correct)
        result[5] += (t>=6 and duplicate)
        result[7] = sum(v!=u for v,u in zip(expected,values))
        result[6] += result[7]
        result[8] += len(q)
        result[9] += sum(grp[i]!=grp[j] for i,j in it.combinations(q,2))
    return result


def keys(src):
    return [i for i in range(96) if i not in src['keys']][:16]


def live(s,fit,arm,base):
    seed = s['seed']
    src = world(seed)
    p = Person(arm,seed,base)
    internal = arm in ('core','gate_table','table')
    locations = keys(src)
    history = []
    state = [1]*15
    def mark(label,**info):
        row = record(p,src,label)
        row.update(info)
        row['relation'] = p.directions(locations).tolist() if internal and label not in ('birth','rules','lesson') else None
        history.append(row)
    mark('birth')
    p.teach_rules([z[:3] for z in src['train']],[z[3] for z in src['train']])
    mark('rules')
    p.lesson(src['keys'][:8],src['values'][:8])
    mark('lesson')
    for raw in s['reports'][:4]:
        state = observe(state,list(enumerate(raw)),fit['rule'])
    if internal:
        p.lesson(locations,state+[2])
    mark('calibration',external=None if internal else state)
    for t,(j,claim) in enumerate(s['proposals']):
        guard()
        if internal:
            state = p.directions(locations[:15]).tolist()
        q = decide('learn',state,fit,s['order'][t])
        h = [s['reports'][t+4][q[0]]]
        prior = int(p.directions([src['keys'][j]])[0])
        if t==6:
            if internal:
                p.lesson(locations[15:],h[:1])
            mark('pending',query=q,pending=[j,claim],external=None if internal else state+h[:1])
            if internal:
                h[0] = int(p.directions(locations[15:])[0])
        h.extend(s['reports'][t+4][i] for i in q[1:])
        new = observe(state,list(zip(q,h)),fit['rule'])
        if internal:
            changed = [z for z in range(15) if new[z]!=state[z]]
            edits = [locations[z] for z in changed]
            values = [new[z] for z in changed]
            if t==6:
                edits.append(locations[15]);values.append(2)
            if edits:
                p.lesson(edits,values)
        state = new
        accept = int(sum(h)>=2)
        written = bool(accept and p.teach_places([src['keys'][j]],[claim]))
        mark('message'+str(t),query=q,answers=h,prior=prior,written=written,external=None if internal else state)
    p.lesson(src['keys'][8:],src['values'][8:])
    mark('continue')
    return history


def summary(rows,n):
    totals = {k:np.sum(v,axis=0).tolist() for k,v in rows.items()}
    draws = np.random.default_rng(1177).integers(n,size=(5000,n))
    tests,gates = {},{}
    for arm in ARMS:
        for method in METHODS[1:]:
            k = arm+'/'+method
            for col in (2,4):
                d = np.array(rows[arm+'/learn'])[:,col]-np.array(rows[k])[:,col]
                ci = np.quantile(d[draws].mean(1),[.025,.975]).tolist()
                label = k+('/all' if col==2 else '/after')
                tests[label] = dict(diff=int(d.sum()),ci=ci,wins=int((d<0).sum()),ties=int((d==0).sum()))
                if ((arm=='stable' and col==2 and method in ('random','shuffle','frequency')) or
                        (arm=='switch' and col==4 and method in ('freeze','random'))):
                    gates[label] = ci[1]<0
    a,b = totals['stable/learn'],totals['stable/random']
    gates.update(wrong=a[0]<=b[0],miss=a[1]<=b[1],duplicate=a[3]<b[3])
    return dict(totals=totals,tests=tests,gates=gates,primary={k:v[2] for k,v in totals.items()},
                passed=all(gates.values()) if n>1 else None)


def save(path,obj):
    path.write_bytes(encode(obj)+b'\n')


def main(dest,pilot):
    guard()
    dest.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    fit = fit_model()
    duration = time.perf_counter()-start
    seeds = [230999] if pilot else list(range(231000,231128))
    rows,core = {},{}
    base = Backbone(public_seed(seeds[0]))
    with (dest/'events.jsonl.gz').open('xb') as file,gzip.GzipFile(filename='',fileobj=file,mode='wb',mtime=0) as f:
        for arm in ARMS:
            for seed in seeds:
                guard()
                s = scene(seed,arm)
                data = {}
                for method in METHODS:
                    events = run_policy(s,fit,method)
                    z = score(s,events)
                    rows.setdefault(arm+'/'+method,[]).append(z)
                    data[method] = [events,z]
                f.write(encode([s,data])+b'\n')
                if seed==seeds[0] and arm in ARMS[:2]:
                    for mode in (('core','gate_table','table','online','frozen') if arm=='stable' else ('core','gate_table')):
                        core[arm+'/'+mode] = live(s,fit,mode,base if mode in ('core','frozen') else None)
    save(dest/'core.json',core)
    report = summary(rows,len(seeds))
    paths = [HERE/f for f in ('PLAN.md','run1177.py','audit.py')]+[CORE/f for f in ('person.py','journey.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    report.update(seeds=seeds,fit=fit,columns=COLUMNS,train_seconds=duration,seconds=time.perf_counter()-start,
                  python=sys.version.split()[0],numpy=np.__version__,shared=base.size+base.index_size,
                  sources={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths})
    save(dest/'report.json',report)
    print('worlds',len(seeds),'rule',fit['rule'],'gates',report['gates'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args = cli.parse_args()
    main(args.dest,args.pilot)
