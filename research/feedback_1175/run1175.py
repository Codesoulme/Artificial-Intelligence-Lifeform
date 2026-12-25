"""T1175. Randomize whole feedback policies and fit a bounded-history arbitration table."""
import argparse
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
ROUTES = ('mix_age','mix_check','mix_other','oldest','check','other','alternate')
READERS = ('logged','dense','own','latest')
CONTROLS = ('alternate/own','oldest/own','alternate/latest','oldest/latest')


def guard():
    old.guard()
    if (HERE/'STOP').exists():
        raise RuntimeError('STOP')


def schedule(seeds):
    return np.array([np.random.default_rng(1175000+s).integers(16,size=32) for s in seeds])


def step(log,wait,k,order,t,route,coin,net):
    # Neither the time of the intervention nor the outcomes of pending probes enter here.
    n = len(log)
    raw = env.features(np.repeat(log,2,axis=0),np.tile([0,1],n))
    prob = env.predict(raw,net,'own').reshape(n,2)
    v = raw.reshape(n,2,17)
    own = prob>=.5
    fast = np.where(v[:,:,1]==0,own,v[:,:,1]>0)
    bins = (v[:,:,1]*v[:,:,2]>0).astype(int)+2*(v[:,:,5]*v[:,:,6]<0)+4*(abs(prob-.5)>=.25)
    recent = np.concatenate((wait,log//2),axis=1)
    ages = np.where(recent[:,None,:]==np.arange(2)[None,:,None],np.arange(1,11),10).min(2)
    conflict = own!=fast
    priority = np.where(((ages.max(1)<4)&(conflict.sum(1)==1)&(route%3!=0))[:,None],
                        conflict^(route[:,None]%3==2),ages)
    priority = np.where((route==6)[:,None],[1-t%2,t%2],priority)
    first = old.choose(priority,k,order)
    q = np.where((route<3)&(coin<4),coin,first)
    return q,first,own,fast,bins


def simulate(k,order,route,coins,feedback,net):
    n = len(k)
    ix = np.arange(n)
    log = np.full((n,8),-1,np.int8)
    wait = np.full((n,2),-1,int)
    q = np.empty((n,32),int)
    first,sel,label = q.copy(),q.copy(),q.copy()
    own = np.ones((n,32,2),bool)
    fast,latest,bins = own.copy(),own.copy(),own.astype(int)
    for t in range(32):
        if t>=3:
            j = t-3
            log[:,1:] = log[:,:-1].copy()
            log[:,0] = 2*sel[:,j]+label[:,j]
            latest[:,t] = latest[:,t-1]
            latest[ix,t,sel[:,j]] = label[:,j]
        q[:,t],first[:,t],own[:,t],fast[:,t],bins[:,t] = step(log,wait,k[:,t],order[:,t],t,route,coins[:,t],net)
        sel[:,t] = k[ix,t,q[:,t]]
        label[:,t] = feedback(t,q[:,t])
        wait[:,1] = wait[:,0]
        wait[:,0] = sel[:,t]
    return dict(q=q,first=first,sel=sel,label=label,own=own,fast=fast,bins=bins,latest=latest)


def assign():
    gen = np.random.default_rng(1175)
    return np.array([gen.permutation(np.repeat(np.arange(3),16)) for _ in range(16)]).reshape(2,8,48).transpose(0,2,1).ravel()


def learn(a,route,kind=None,truth=None):
    if kind is None:
        kind,truth = a['sel'][...,None],a['label'][...,None]
        # All inverse propensities are rescaled by 13/16 so counts stay integral.
        weight = np.where(a['q']==a['first'],1,13)[...,None]
    else:
        weight = np.ones_like(kind)
    own,fast,bins = [np.take_along_axis(a[key],kind,axis=2) for key in ('own','fast','bins')]
    counts = []
    for b in range(8):
        rows = weight*((bins==b)&(own!=fast))
        counts.append([int((rows*(d!=truth))[:384].sum()) for d in (own,fast)])
    gate = np.array([x>y for x,y in counts])
    cost = (weight*(np.where(gate[bins],fast,own)!=truth)).sum((1,2))
    selection = [int(cost[384:][route[384:]==r].sum()) for r in range(3)]
    return dict(counts=counts,gate=gate.tolist(),selection=selection,route=ROUTES[np.argmin(selection)])


def train():
    seeds = range(226000,226768)
    ws = env.worlds(seeds)
    _,k,m,y,*_ = env.ledger(ws,'random',list(env.TRAIN)*96)
    truth = (m==y).astype(int)
    order = np.array([w['order'] for w in ws])
    route,coins = assign(),schedule(seeds)
    net = dict(own=old.bases()['own'])
    def collect(labels):
        return simulate(k,order,route,coins,lambda t,q:labels[np.arange(len(q)),t,q],net)
    a = collect(truth)
    mask = np.ones_like(truth,bool)
    np.put_along_axis(mask,a['q'][...,None],False,axis=2)
    altered = collect(truth^mask)
    assert all(np.array_equal(a[key],altered[key]) for key in a)
    logged = learn(a,route)
    assert logged==learn(altered,route)
    return dict(net=net,logged=logged,dense=learn(a,route,k,truth),flips=int(mask.sum()),
                digest=digest([route.tolist(),a['q'].tolist(),a['first'].tolist(),a['label'].tolist()]))


def readout(a,fit):
    result = {r:np.where(np.array(fit[r]['gate'])[a['bins']],a['fast'],a['own']) for r in READERS[:2]}
    return dict(**result,own=a['own'],latest=a['latest'])


def live(w,k,m,y,fit):
    seed = w['seed']
    b = Backbone(public_seed(seed))
    p = Person('core',seed,b)
    p.lesson(env.KEYS,[0]*10+env.CONTROL)
    queue = []
    def state():
        return dict(**env.snapshot(p),pending=queue.copy(),combined=digest([p.state(),queue]))
    trace = [state()]
    route = np.array([ROUTES.index(fit['logged']['route'])])
    for t,coin in enumerate(schedule([seed])[0]):
        guard()
        receipt = None
        if t>=3:
            j,q,c,v = queue.pop(0)
            bit = int(v==y[j,q])
            receipt = [j,q,bit]
            mem = [2*c+bit]+env.unpack(p)[:7]
            p.lesson(env.KEYS[:10],mem+[0]*(8-len(mem))+list(divmod(len(mem),4)))
        mem = env.unpack(p)
        log = np.array([mem+[-1]*(8-len(mem))],np.int8)
        wait = np.array([[z[2] for z in reversed(queue)]+[-1]*(2-len(queue))])
        q,_,own,fast,bins = step(log,wait,k[t:t+1],np.array([w['order'][t]]),t,route,coin,fit['net'])
        decision = np.where(np.array(fit['logged']['gate'])[bins],fast,own)[0]
        answers = m[t]^~decision[k[t]]
        q = int(q[0])
        queue.append([t,q,int(k[t,q]),int(m[t,q])])
        trace.append(dict(**state(),receipt=receipt,q=q,answers=answers.tolist(),accept=decision.tolist()))
    return dict(seed=seed,trace=trace,personal=p.gate.nbytes+p.places.nbytes,shared=b.size+b.index_size)


def contrast(traces,k,truth,cut):
    # Compare with the keep policy's decision on the same questions in each branch.
    keep,noise,both = (traces[b] for b in ('keep','noise','both'))
    ix = np.arange(len(k))
    c = k[ix,cut,noise[0][ix,cut]]
    prefix = np.arange(32)[None,:]<=cut[:,None]+3
    assert np.array_equal(noise[0][prefix],both[0][prefix])
    assert np.array_equal(noise[1][prefix],both[1][prefix])
    result = []
    for d in range(8):
        t = cut+3+d
        a,b,r = [v[1][ix,t,c] for v in (keep,noise,both)]
        mask = k[ix,t]==c[:,None]
        def cost(value):
            return int((mask&(value[:,None]!=truth[ix,t])).sum())
        result.append([int((b!=r).sum()),int(mask.sum()),cost(b)-cost(a),cost(r)-cost(a),int((a!=b).sum()),int((a!=r).sum())])
    return result


def summarize(rows,n,main,demo):
    totals = {k:v.sum(0).tolist() for k,v in rows.items()}
    changes = {key[5:]:sum(rows[b+key[4:]] for b in old.ARMS[2:]) for key in rows if key.startswith('keep/')}
    primary = {k:int(v[:,2].sum()) for k,v in changes.items()}
    miss = {k:int(v[:,4].sum()) for k,v in changes.items()}
    tests,gates = {},{}
    draws = np.random.default_rng(1175).integers(n,size=(5000,n))
    for name,v in changes.items():
        diff = changes[main][:,2]-v[:,2]
        ci = np.quantile(diff[draws].mean(1),[.025,.975]).tolist()
        tests[name] = dict(diff=int(diff.sum()),ci=ci,wins=int((diff<0).sum()),ties=int((diff==0).sum()))
        if name in CONTROLS:
            gates[name] = ci[1]<0
    for b,j in [('keep',0),('noise',1),('split',3),('unanimous',3)]:
        gates[b] = totals[b+'/'+main][j]<=totals[b+'/alternate/own'][j]
    gates['coverage'] = miss[main]<=miss['alternate/own']
    gates['core'] = demo['mismatch']==0
    return dict(primary=primary,miss=miss,tests=tests,gates=gates,totals=totals,passed=all(gates.values()) if n>1 else None)


def main(dest,pilot):
    guard()
    dest.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    fit = train()
    training = time.perf_counter()-start
    seeds = [226999] if pilot else list(range(227000,227128))
    ws = env.worlds(seeds)
    order,coins = np.array([w['order'] for w in ws]),schedule(seeds)
    chosen = fit['logged']['route']
    key = chosen+'/logged'
    rows,traces = {},{}
    ix = np.arange(len(ws))
    with (dest/'events.jsonl.gz').open('xb') as file,gzip.GzipFile(filename='',fileobj=file,mode='wb',mtime=0) as f:
        for w in ws:
            f.write(encode(w)+b'\n')
        for arm in old.ARMS:
            _,k,m,y,_,_,cut = env.ledger(ws,'alternate',[arm]*len(ws))
            def feedback(t,q):
                return ((m[ix,t,q]==y[ix,t,q])^((arm=='noise')&(t==cut))).astype(int)
            for policy in [chosen]+[p for p in ROUTES if p!=chosen]:
                guard()
                a = simulate(k,order,np.full(len(ws),ROUTES.index(policy)),coins,feedback,fit['net'])
                values = readout(a,fit)
                if policy==chosen:
                    ref = np.take_along_axis(values['logged'],k,axis=2)!=(m==y)
                    traces[arm] = a['q'],values['logged']
                    if arm=='keep':
                        stable = m==y
                    if arm=='return':
                        demo = live(ws[0],k[0],m[0],y[0],fit)
                        expected = m[0]^~np.take_along_axis(values['logged'][0],k[0],axis=1)
                        demo['mismatch'] = sum(int(item['q']!=a['q'][0,t])+int(np.count_nonzero(item['answers']!=expected[t]))
                                               for t,item in enumerate(demo['trace'][1:]))
                        env.env.write(dest/'core.json',demo)
                prefix = arm+'/'+policy+'/'
                for reader,value in values.items():
                    rows[prefix+reader] = old.score(k,m,y,cut,arm,a['sel'],value,ref)
                for i,s in enumerate(seeds):
                    detail = {r:[np.packbits(v[i].ravel(),bitorder='little').tolist(),rows[prefix+r][i].tolist()] for r,v in values.items()}
                    f.write(encode([arm,policy,s,a['q'][i].tolist(),a['label'][i,:29].tolist(),detail])+b'\n')
    report = summarize(rows,len(ws),key,demo)
    paths = [HERE/p for p in ('PLAN.md','run1175.py','audit.py')]+[PRIOR/p for p in ('run1173.py','audit.py')]
    src = env.last.read(PRIOR/'results/report.json')['sources']
    paths += [(ROOT/p if (ROOT/p).is_file() else ROOT/'github_core'/p) for p in src if not p.startswith('research/inquiry_1173/')]
    report.update(seeds=seeds,columns=old.COLUMNS,fit=fit,main=key,contrast=contrast(traces,k,stable,cut),
                  train_seconds=training,seconds=time.perf_counter()-start,python=sys.version.split()[0],numpy=np.__version__,
                  sources={p.relative_to(ROOT).as_posix():env.env.prev.base.twins.prev.sha(p) for p in paths})
    env.env.write(dest/'report.json',report)
    print('worlds',len(seeds),'main',key,'core',demo['mismatch'],'criteria',report['passed'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args = cli.parse_args()
    main(args.dest,args.pilot)
