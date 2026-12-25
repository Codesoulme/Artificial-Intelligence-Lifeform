"""T1176. Learn a joint observation model from single probes and test deferred revision."""
import argparse
from functools import lru_cache
import gzip
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent/'inquiry_1173'
sys.path.insert(0,str(PRIOR))
import run1173 as old
import numpy as np
from person import Backbone, Person, public_seed, digest, encode

env = old.prev
ARMS = (*old.ARMS,'double')
RULES = ('joint','local','pair','twice','erase')
NAMES = (*RULES,'posterior','own','full','latest')
COLUMNS = ('all','eight','five','unaffected','harm','rescue','different','anchor','stage','cancel',
           'repeat_requests','cross_requests','accept_repeat','accept_cross','veto','pending_end')
BITS = np.array([[0,0],[1,0],[0,1],[1,1]])
XOR = np.arange(4)[:,None]^np.arange(4)
INITIAL = (2,2,0,0,0,0,0,0,0,0)


def guard():
    old.guard()
    if (HERE/'STOP').exists():
        raise RuntimeError('STOP')


def probes(ws):
    # This schedule uses only issued categories, independent of all observed outcomes.
    k = (np.ptp(np.array([w['votes'] for w in ws]),axis=-1)>0).astype(int)
    order = np.array([w['order'] for w in ws])
    ask = np.empty_like(order)
    age = np.full((len(ws),2),10)
    for t in range(32):
        ask[:,t] = old.choose(age,k[:,t],order[:,t])
        age = np.minimum(10,age+1)
        age[np.arange(len(ws)),k[np.arange(len(ws)),t,ask[:,t]]] = 1
    return ask


def data(ws,branches,q):
    _,k,m,y,_,_,cut = env.ledger(ws,'alternate',['keep' if b=='double' else b for b in branches])
    sel = np.take_along_axis(k,q[...,None],axis=2)[...,0]
    truth = (m==y).astype(int)
    def measure(z):
        return np.take_along_axis(z,q[...,None],axis=2)[...,0]
    hits = measure(truth)
    mask = np.ones_like(truth,bool)
    np.put_along_axis(mask,q[...,None],False,axis=2)
    assert np.array_equal(measure(truth^mask),hits)
    for i,b in enumerate(branches):
        if b in ('noise','double'):
            hits[i,cut[i]:cut[i]+1+int(b=='double')] ^= 1
    return k,m,y,cut,sel,hits


def fit_model():
    ws = env.worlds(range(228000,228768))
    q = probes(ws)
    *_,sel,hits = data(ws,list(env.TRAIN)*96,q)
    wrong = BITS.T[sel]!=hits[...,None]
    flip = np.array([.91,.03,.03,.03])
    noise = np.array([.1,.1])
    trace = []
    for iteration in range(25):
        guard()
        mat = flip[XOR]
        likelihood = np.where(wrong,noise[sel,None],1-noise[sel,None])
        forward = np.empty_like(likelihood)
        mass = np.empty_like(sel,dtype=float)
        for j in range(32):
            f = likelihood[:,j]*(.25 if not j else forward[:,j-1]@mat)
            mass[:,j] = f.sum(1)
            forward[:,j] = f/mass[:,j,None]
        trace.append([flip.tolist(),noise.tolist(),float(np.log(mass).sum())])
        if iteration==24:
            break
        back = np.ones((len(q),4))
        transitions = np.zeros((4,4))
        mismatch = np.empty_like(mass)
        for j in range(31,-1,-1):
            mismatch[:,j] = (forward[:,j]*back*wrong[:,j]).sum(1)
            if j:
                right = back*likelihood[:,j]/mass[:,j,None]
                transitions += mat*(forward[:,j-1].T@right)
                back = right@mat.T
        assert abs(transitions.sum()-31*len(ws))<1e-6
        flip = np.array([transitions[XOR==v].sum() for v in range(4)])/transitions.sum()
        noise = np.array([mismatch[sel==c].mean() for c in range(2)])
    assert min(np.diff([z[2] for z in trace]))>=-1e-8
    assert np.all(flip@BITS<.5) and np.all(noise<.5)
    return dict(trace=trace,probes=digest([q.tolist(),sel.tolist(),hits.tolist()]),labels=int(q.size),
                unselected=int(q.size*3),net=old.bases())


def reader(fit):
    flips,error,_ = fit['trace'][-1]
    mat = np.array(flips)[XOR]
    @lru_cache(None)
    def estimate(newest):
        state = np.full(4,.25)
        for symbol in reversed(newest):
            c,v = divmod(symbol,2)
            state = (state@mat)*np.where(BITS[:,c]==v,1-error[c],error[c])
            state /= state.sum()
        return tuple((state@BITS).tolist())
    return estimate


def update(state,symbol,length,rule,estimate):
    # State is exactly two committed rows, two provisional flags and six receipt rows.
    x = list(state)
    c,v = divmod(symbol,2)
    x[4:] = [symbol]+x[4:9]
    stats = [0]*8
    if rule=='erase':
        x[2:4] = [0,0]
    if x[c]==2:
        x[c] = v
        stats[0] = 1
    elif x[c]==v:
        stats[2] = x[2+c]
        x[2+c] = 0
    else:
        repeated = x[2+c]
        stats[1] = 1-repeated
        x[2+c] = 1
        joint = rule in ('joint','pair','erase') and length>=2 and x[5]//2!=c and x[3-c]
        if joint or repeated:
            prob = estimate(tuple(x[4:4+length]))
            for z in ([c,1-c] if joint else [c]):
                cross = int(z!=c or not repeated)
                stats[3+cross] += 1
                if rule in ('pair','twice') or (prob[z]-.5)*(1-2*x[z])>1e-12:
                    x[z] ^= 1
                    x[2+z] = 0
                    stats[5+cross] += 1
                else:
                    stats[7] += 1
    return tuple(x),stats


def evaluate(sel,hit,fit,estimate):
    n = len(sel)
    log = env.records(sel,hit)
    raw = env.features(np.repeat(log.reshape(-1,8),2,axis=0),np.tile([0,1],n*32))
    decisions = {m:(env.predict(raw,fit['net'],m)>=.5).reshape(n,32,2) for m in ('own','full')}
    decisions['latest'] = env.baseline(sel,hit,(.03,.05))[0]
    decisions['posterior'] = np.ones((n,32,2),bool)
    results,stats = {},{}
    for name in RULES:
        guard()
        metadata = np.zeros((n,9),int)
        states = np.empty((n,32,10),np.int8)
        for i in range(n):
            x = INITIAL
            for t in range(32):
                if t>=3:
                    size = min(t-2,6)
                    x,events = update(x,int(log[i,t,0]),size,name,estimate)
                    metadata[i,:8] += events
                    if name=='joint':
                        decisions['posterior'][i,t] = np.array(estimate(x[4:4+size]))>=.5-1e-12
                states[i,t] = x
            metadata[i,8] = sum(x[2:4])
        decisions[name] = states[:,:,:2]!=0
        stats[name] = metadata
        results[name] = states
    return decisions,stats,results


def live(w,arm,k,m,y,fit,estimate):
    seed = w['seed']
    b = Backbone(public_seed(seed))
    person = Person('core',seed,b)
    person.lesson(env.KEYS,list(INITIAL)+env.CONTROL)
    queue = []
    def capture():
        return dict(**env.snapshot(person),queue=queue.copy(),combined=digest([person.state(),queue]))
    trace = [capture()]
    for t in range(32):
        guard()
        receipt = None
        before = person.directions(env.KEYS).tolist()
        assert before[10:]==env.CONTROL
        target = tuple(before[:10])
        changes = []
        if t>=3:
            j,a,c,v = queue.pop(0)
            bit = int(v==y[j,a])^int(arm in ('noise','double') and 0<=j-w['cut']<=int(arm=='double'))
            receipt = [j,a,c,bit]
            target,_ = update(target,2*c+bit,min(t-2,6),'joint',estimate)
            changes = [z for z in range(10) if before[z]!=target[z]]
            if changes:
                person.lesson([env.KEYS[z] for z in changes],[target[z] for z in changes])
        after = person.directions(env.KEYS).tolist()
        assert after==list(target)+env.CONTROL
        # Rebuild the query priority from the two pending probes and six arrived symbols.
        recent = [a[2] for a in queue[::-1]]+[a//2 for a in after[4:4+max(0,min(t-2,6))]]
        age = [recent.index(c)+1 if c in recent else 10 for c in (0,1)]
        a = int(old.choose(np.array([age]),k[t:t+1],np.array([w['order'][t]]))[0])
        queue.append([t,a,int(k[t,a]),int(m[t,a])])
        answers = [int(v)^int(after[c]==0) for c,v in zip(k[t],m[t])]
        trace.append(dict(**capture(),q=a,receipt=receipt,rows=after,changed=changes,answers=answers))
    return dict(seed=seed,trace=trace,personal=person.gate.nbytes+person.places.nbytes,shared=b.size+b.index_size)


def score(k,m,y,cut,arm,value,keep,stats):
    age = np.arange(32)[None,:,None]-cut[:,None,None]-{'noise':3,'double':3,'return':5}.get(arm,0)
    window = (age>=0)&(age<8)
    unchanged = (k!=int(arm=='split'))&(arm in ('split','unanimous'))
    actual = np.take_along_axis(value,k,axis=2)
    baseline = np.take_along_axis(keep,k,axis=2)
    wrong = actual!=(m==y)
    different = actual!=baseline
    fields = [wrong,wrong&window,wrong&window&(age>=3),wrong&window&unchanged,
              window&different&wrong,window&different&~wrong,window&different]
    return np.column_stack([z.sum((1,2)) for z in fields]+[stats])


def summarize(rows,n,core):
    totals = {k:v.sum(0).tolist() for k,v in rows.items()}
    p = {m:sum(rows[b+'/'+m][:,2] for b in old.ARMS[2:]) for m in NAMES}
    draws = np.random.default_rng(1176).integers(n,size=(5000,n))
    tests,gates = {},{}
    for name in NAMES[1:]:
        d = p['joint']-p[name]
        ci = np.quantile(d[draws].mean(1),[.025,.975]).tolist()
        tests[name] = dict(diff=int(d.sum()),ci=ci,wins=int((d<0).sum()),ties=int((d==0).sum()))
        if name not in ('local','erase'):
            gates[name] = ci[1]<0
    for b,j in [('keep',0),('noise',1),('double',1),('split',3),('unanimous',3)]:
        gates[b] = totals[b+'/joint'][j]<=totals[b+'/own'][j]
    gates['core'] = all(v['mismatch']==0 for v in core.values())
    return dict(primary={m:int(x.sum()) for m,x in p.items()},tests=tests,totals=totals,gates=gates,
                passed=all(gates.values()) if n>1 else None)


def main(dest,pilot):
    guard()
    dest.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    fit = fit_model()
    duration = time.perf_counter()-start
    estimate = reader(fit)
    seeds = [228999] if pilot else list(range(229000,229128))
    ws = env.worlds(seeds)
    q = probes(ws)
    n = len(ws)
    rows,core = {},{}
    with (dest/'events.jsonl.gz').open('xb') as file,gzip.GzipFile(filename='',fileobj=file,mode='wb',mtime=0) as f:
        for w in ws:
            f.write(encode(w)+b'\n')
        for arm in ARMS:
            k,m,y,cut,sel,hit = data(ws,[arm]*n,q)
            decision,stats,states = evaluate(sel,hit,fit,estimate)
            if arm=='keep':
                keep = decision
            for name in NAMES:
                rows[arm+'/'+name] = score(k,m,y,cut,arm,decision[name],keep[name],stats.get(name,np.zeros((n,9),int)))
            demo = live(ws[0],arm,k[0],m[0],y[0],fit,estimate)
            demo['mismatch'] = sum(int(v['q']!=q[0,t])+int(v['rows'][:10]!=states['joint'][0,t].tolist())
                                   for t,v in enumerate(demo['trace'][1:]))
            core[arm] = demo
            for i,s in enumerate(seeds):
                details = {m:[np.packbits(decision[m][i].ravel(),bitorder='little').tolist(),rows[arm+'/'+m][i].tolist()] for m in NAMES}
                f.write(encode([arm,s,q[i].tolist(),hit[i,:29].tolist(),details,states['joint'][i].tolist()])+b'\n')
    env.env.write(dest/'core.json',core)
    report = summarize(rows,n,core)
    paths = [HERE/p for p in ('PLAN.md','run1176.py','audit.py')]+[PRIOR/'run1173.py']
    src = env.last.read(PRIOR/'results/report.json')['sources']
    paths += [(ROOT/p if (ROOT/p).is_file() else ROOT/'github_core'/p) for p in src if not p.startswith('research/inquiry_1173/')]
    report.update(seeds=seeds,fit=fit,columns=COLUMNS,train_seconds=duration,seconds=time.perf_counter()-start,
                  python=sys.version.split()[0],numpy=np.__version__,sources={p.relative_to(ROOT).as_posix():env.env.prev.base.twins.prev.sha(p) for p in paths})
    env.env.write(dest/'report.json',report)
    print('worlds',n,'fit',fit['trace'][-1],'gates',report['gates'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args = cli.parse_args()
    main(args.dest,args.pilot)
