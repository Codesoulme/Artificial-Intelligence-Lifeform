"""T1178. Joint recurrent learning on a graph of source pairs. Local synthetic data only."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent/'sources_1177'
sys.path.insert(0,str(PRIOR))
import run1177 as prev
import numpy as np
from journey import Person, Backbone, public_seed, world, record, digest, encode

EDGES = prev.PAIRS
ADJ = np.array([[len(set(a)&set(b))==1 for b in EDGES] for a in EDGES],float)/8
COMB = np.array(list(itertools.combinations(range(6),3)))
INDEX = np.array([[prev.PAIR.get(tuple(sorted((i,j))),-1) for j in range(6)] for i in range(6)])
LEFT,RIGHT = np.array(EDGES).T
METHODS = ('graph','explore','local','continuous','frozen','legacy','frequency','random','shuffle','given')
ARMS = ('stable','switch','return')
COLUMNS = ('false_accept','miss','errors','duplicates','early_errors','late_errors','early_dup','late_dup',
           'memory_sum','memory_end','total_errors','false_opportunities','true_opportunities','same_prior','actual_false_writes')


def guard():
    prev.guard()
    if (HERE/'STOP').exists():
        raise RuntimeError('STOP')


def scene(seed,arm):
    rng = np.random.default_rng(1178000+seed)
    first = prev.groups(rng)
    while True:
        second = prev.groups(rng)
        if all(second[a]!=second[b] for a,b in EDGES if first[a]==first[b]):
            break
    cut = int(rng.integers(8,17))
    initial = world(seed)['values'][:4]
    current = initial.copy()
    messages,truth = [],[]
    for _ in range(3):
        chunk = [[j,z] for j in range(4) for z in range(4) if z!=current[j]]
        rng.shuffle(chunk)
        signs = rng.permutation([0,1]*6).tolist()
        for (j,v),real in zip(chunk,signs):
            assert current[j]!=v
            if real:
                current[j] = v
        messages.extend(chunk)
        truth.extend(signs)
    order = [rng.permutation(6).tolist() for _ in messages]
    coins = (rng.integers(5,size=36)==0).tolist()
    perm = rng.permutation(6).tolist()
    labels = rng.integers(2,size=4).tolist()+truth
    shared = (rng.random((40,3))<.2).astype(int)
    local = (rng.random((40,6))<.03).astype(int)
    groups = [second if arm!='stable' and t>=cut and (arm!='return' or t<cut+10) else first for t in range(-4,36)]
    reports = (np.array(labels)[:,None]^np.take_along_axis(shared,np.array(groups),axis=1)^local).tolist()
    return dict(seed=seed,arm=arm,initial=initial,messages=messages,truth=truth,groups=groups,cut=cut,
                reports=reports,order=order,coins=coins,perm=perm)


def training_data():
    ws = [scene(s,ARMS[i%3]) for i,s in enumerate(range(232000,232512))]
    obs = np.array([w['reports'] for w in ws],np.int8)
    mask = np.ones_like(obs,bool)
    mask[:,4:] = False
    np.put_along_axis(mask[:,4:],np.array([w['order'] for w in ws])[:,:,:3],True,axis=2)
    visible = mask[:,:,LEFT]&mask[:,:,RIGHT]
    def reduce(x):
        return np.where(visible,x[:,:,LEFT]==x[:,:,RIGHT],-1).astype(np.int8)
    raw = reduce(obs)
    assert np.array_equal(raw,reduce(obs^~mask))
    return raw.transpose(1,0,2).copy(),dict(log=digest(raw.tolist()),flips=int((~mask).sum()),
                                           receipts=int(mask.sum()),targets=int(visible.sum()))


def inputs(raw,local):
    same,diff = (raw==1).astype(float),(raw==0).astype(float)
    neigh = np.zeros_like(ADJ) if local else ADJ
    return np.stack((same,diff,same@neigh,diff@neigh,np.ones_like(same)),axis=-1),neigh


def objective(w,raw,features,neigh):
    # h, mean adjacent h, agreement, disagreement, two adjacent means, bias, read scale and bias.
    u = features@w[2:7]
    h = np.full(raw.shape[1:],1/15)
    states = [h]
    for obs in u:
        h = np.tanh(w[0]*h+w[1]*(h@neigh)+obs)
        states.append(h)
    history = np.array(states[:-1])
    pred = w[7]*history+w[8]
    mask = raw>=0
    loss = ((np.logaddexp(0,pred)-pred*raw)*mask).sum()/mask.sum()
    dz = (1/(1+np.exp(-pred))-raw)*mask/mask.sum()
    grad = np.zeros(9)
    grad[7:] = [(dz*history).sum(),dz.sum()]
    carry = np.zeros_like(h)
    for t in range(len(raw)-1,-1,-1):
        v = carry*(1-states[t+1]**2)
        grad[0] += (v*states[t]).sum()
        grad[1] += (v*(states[t]@neigh)).sum()
        grad[2:7] += features[t].reshape(-1,5).T@v.ravel()
        carry = dz[t]*w[7]+w[0]*v+w[1]*(v@neigh)
    return float(loss),grad


def train(raw,local):
    features,neigh = inputs(raw,local)
    w = np.array([1.,0.,.2,-.4,0.,0.,0.,.5,.85])
    direction = np.random.default_rng(1178).normal(size=9)
    def check():
        loss,grad = objective(w,raw,features,neigh)
        a,b = [objective(w+eps*direction,raw,features,neigh)[0] for eps in (1e-5,-1e-5)]
        err = abs((a-b)/2e-5-grad@direction)
        assert err<1e-7
        return [loss,float(err)]
    start = check()
    m,v = np.zeros(9),np.zeros(9)
    for t in range(1,101):
        if t%5==0:
            guard()
        _,g = objective(w,raw,features,neigh)
        m,v = .9*m+.1*g,.999*v+.001*g*g
        w -= .035*m/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1e-8)
    return dict(start=start,end=check(),weights=w.tolist())


def tick(h,observed,w,local=False,quantize=True):
    agree,disagree = (observed==1).astype(float),(observed==0).astype(float)
    drive = w[0]*h+w[2]*agree+w[3]*disagree+w[6]
    if not local:
        drive += (w[1]*h+w[4]*agree+w[5]*disagree)@ADJ
    out = np.tanh(drive)
    if quantize:
        out = np.rint((out+1)*7.5)/7.5-1
    return out


def costs(h,w):
    return np.rint(1e6/(1+np.exp(-(w[7]*h+w[8])))).astype(int)


def choose(p,order):
    groups = order[:,COMB]
    a,b,c = groups.transpose(2,0,1)
    ix = np.arange(len(p))[:,None]
    score = p[ix,INDEX[a,b]]+p[ix,INDEX[b,c]]+p[ix,INDEX[a,c]]
    return groups[np.arange(len(p)),score.argmin(1)]


def simulate(ws,fit,method):
    n = len(ws)
    local = method=='local'
    w = fit['local' if local else 'graph']['weights']
    h = np.full((n,15),1/15)
    legacy = np.ones((n,15),int)
    counts,seen = np.ones((n,15),int),np.full((n,15),2,int)
    labels = np.array([s['reports'] for s in ws])
    perms = np.array([s['perm'] for s in ws])
    order = np.array([s['order'] for s in ws])
    coins = np.array([s['coins'] for s in ws])
    q = np.empty((n,36,3),int)
    received = np.empty_like(q)
    codes = np.empty((n,37,15),np.int8)
    ix = np.arange(n)[:,None]
    for j in range(40):
        t = j-4
        if j<4:
            obs = (labels[:,j,LEFT]==labels[:,j,RIGHT]).astype(int)
        else:
            p = costs(h,w)
            if method=='legacy':
                p = np.rint(np.array(fit['legacy']['rates'])[legacy]*1e6).astype(int)
            if method=='frequency':
                p = np.rint(counts*1e6/seen).astype(int)
            if method=='shuffle':
                p = p[ix,INDEX[perms[:,LEFT],perms[:,RIGHT]]]
            if method=='given':
                g = np.array([s['groups'][j] for s in ws])
                p = (g[:,LEFT]==g[:,RIGHT]).astype(int)
            picked = choose(p,order[:,t])
            if method=='explore':
                picked = np.where(coins[:,t,None],order[:,t,:3],picked)
            if method=='random':
                picked = order[:,t,:3]
            q[:,t] = picked
            received[:,t] = labels[ix,j,picked]
            visible = np.full((n,6),-1,int)
            visible[ix,picked] = received[:,t]
            a,b = visible[:,LEFT],visible[:,RIGHT]
            obs = np.where((a>=0)&(b>=0),a==b,-1)
        if method=='legacy':
            rule = np.array(fit['legacy']['rule'])
            legacy = np.where(obs>=0,rule[legacy+4*obs],legacy)
        if method=='frequency':
            counts += obs==1
            seen += obs>=0
        if j<4 or method!='frozen':
            h = tick(h,obs,w,local,method!='continuous')
        if j>=3:
            codes[:,j-3] = np.rint((h+1)*7.5)
    return q,received,codes


def score(ws,q,received):
    truth = np.array([s['truth'] for s in ws])
    groups = np.array([s['groups'][4:] for s in ws])
    pick = np.take_along_axis(groups,q,axis=2)
    duplicate = (np.diff(np.sort(pick,axis=2),axis=2)==0).any(2)
    yes = received.sum(2)>1
    wrong = yes!=truth
    arm = ws[0]['arm']
    start = np.array([s['cut'] for s in ws])+(10 if arm=='return' else 0)
    age = np.arange(36)[None,:]-(0 if arm=='stable' else start[:,None])
    window = (age>=0)&(age<{'stable':36,'switch':18,'return':10}[arm])
    early,late = window&(age<6),window&(age>=6)
    actual = np.array([s['initial'] for s in ws])
    expected = actual.copy()
    overlap = np.zeros_like(yes)
    damage = np.empty_like(truth)
    for t in range(36):
        addr,claim = np.array([s['messages'][t] for s in ws]).T
        pos = np.arange(len(ws)),addr
        overlap[:,t] = actual[pos]==claim
        actual[pos] = np.where(yes[:,t],claim,actual[pos])
        expected[pos] = np.where(truth[:,t],claim,expected[pos])
        damage[:,t] = (actual!=expected).sum(1)
    fields = [window&wrong&yes,window&wrong&~yes,window&wrong,window&duplicate,early&wrong,late&wrong,
              early&duplicate,late&duplicate,damage,damage[:,-1:],wrong,window&(truth==0),window&(truth==1),
              window&overlap,window&wrong&yes&~overlap]
    return np.stack([z.sum(1) for z in fields],axis=1)


def packed(h):
    z = np.rint((h+1)*7.5).astype(int)
    return np.stack((z//4,z%4),axis=-1).ravel().tolist()


def unpacked(digits):
    return (np.array(digits[:30]).reshape(1,15,2)@[4,1])/7.5-1


def evidence(q,v):
    rec = dict(zip(q,v))
    return np.array([[int(rec[i]==rec[j]) if i in rec and j in rec else -1 for i,j in EDGES]])


def live(s,fit,arm,base):
    seed = s['seed']
    src = world(seed)
    keys = src['keys']
    loc = [j for j in range(96) if j not in keys][:31]
    person = Person(arm,seed,base)
    trace = []
    weights = fit['graph']['weights']
    def mark(name,**extra):
        row = record(person,src,name)
        row.update(extra)
        trace.append(row)
    def write(idx,val):
        if idx:
            person.lesson(idx,val)
            assert person.events[-1]['written']
    mark('birth')
    person.teach_rules([x[:3] for x in src['train']],[x[-1] for x in src['train']])
    mark('rules')
    write(keys[:8],src['values'][:8])
    mark('lesson')
    h = np.full((1,15),1/15)
    for row in s['reports'][:4]:
        h = tick(h,evidence(range(6),row),weights)
    write(loc,packed(h)+[2])
    mark('calibration')
    for t,(a,claim) in enumerate(s['messages']):
        guard()
        digits = person.directions(loc).tolist()
        h = unpacked(digits)
        q = choose(costs(h,weights),np.array([s['order'][t]]))[0].tolist()
        answers = [s['reports'][t+4][q[0]]]
        if t==18:
            write(loc[-1:],answers)
            mark('pending',query=q,proposal=[a,claim])
            answers[0] = int(person.directions(loc[-1:])[0])
            digits[-1] = answers[0]
        answers.extend(s['reports'][t+4][j] for j in q[1:])
        new = packed(tick(h,evidence(q,answers),weights))+[2]
        edits = [j for j in range(31) if digits[j]!=new[j]]
        write([loc[j] for j in edits],[new[j] for j in edits])
        if sum(answers)>1:
            write([keys[a]],[claim])
        mark('message'+str(t),query=q,answers=answers)
    write(keys[8:],src['values'][8:])
    mark('continue')
    return trace


def summarize(rows,n):
    totals = {k:v.sum(0).tolist() for k,v in rows.items()}
    draws = np.random.default_rng(1178).integers(n,size=(5000,n))
    tests,gates = {},{}
    for arm in ARMS:
        target = rows[arm+'/graph'][:,2]
        for method in METHODS[1:]:
            name = arm+'/'+method
            diff = target-rows[name][:,2]
            ci = np.quantile(diff[draws].mean(1),[.025,.975]).tolist()
            tests[name] = dict(diff=int(diff.sum()),ci=ci,wins=int((diff<0).sum()),ties=int((diff==0).sum()))
            if arm=='switch' and method in ('random','frozen','legacy','frequency'):
                gates[method] = ci[1]<0
    a,b = totals['switch/graph'],totals['switch/legacy']
    gates.update(wrong=a[0]<b[0],miss=a[1]<b[1])
    for arm in ('stable','return'):
        gates[arm] = totals[arm+'/graph'][2]<=totals[arm+'/legacy'][2]
    return dict(totals=totals,tests=tests,gates=gates,primary={k:v[2] for k,v in totals.items()},
                passed=all(gates.values()) if n>1 else None)


def main(dest,pilot):
    guard()
    dest.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    raw,meta = training_data()
    legacy = json.loads((PRIOR/'results/report.json').read_bytes())['fit']
    fit = dict(graph=train(raw,False),local=train(raw,True),training=meta,legacy={k:legacy[k] for k in ('rule','rates')})
    train_time = time.perf_counter()-start
    seeds = [232999] if pilot else list(range(233000,233128))
    rows = {}
    with (dest/'events.jsonl.gz').open('xb') as file,gzip.GzipFile(filename='',fileobj=file,mode='wb',mtime=0) as f:
        for arm in ARMS:
            ws = [scene(seed,arm) for seed in seeds]
            data = [{} for _ in seeds]
            for method in METHODS:
                guard()
                q,arrivals,codes = simulate(ws,fit,method)
                scores = score(ws,q,arrivals)
                rows[arm+'/'+method] = scores
                for i in range(len(ws)):
                    data[i][method] = [q[i].tolist(),arrivals[i].tolist(),scores[i].tolist()]
                    if method=='graph':
                        data[i][method].append(codes[i].tolist())
            for s,episode in zip(ws,data):
                f.write(encode([s,episode])+b'\n')
            if arm=='switch':
                base = Backbone(public_seed(seeds[0]))
                demo = {a:live(ws[0],fit,a,base if a=='core' else None) for a in ('core','gate_table')}
                prev.save(dest/'core.json',demo)
    report = summarize(rows,len(ws))
    paths = [HERE/p for p in ('PLAN.md','run1178.py','audit.py')]+[PRIOR/'run1177.py',PRIOR/'results/report.json']
    paths += [prev.CORE/p for p in ('person.py','journey.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    report.update(seeds=seeds,fit=fit,columns=COLUMNS,train_seconds=train_time,seconds=time.perf_counter()-start,
                  python=sys.version.split()[0],numpy=np.__version__,shared=base.size+base.index_size,
                  sources={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths})
    prev.save(dest/'report.json',report)
    print('worlds',len(seeds),'fit',fit['graph'],'gates',report['gates'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args = cli.parse_args()
    main(args.dest,args.pilot)
