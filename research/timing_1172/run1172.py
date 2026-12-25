"""T1172. Causal, two-channel history reader and factorial controls."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'duration_1171'))
import run1171 as last
import numpy as np
from person import Backbone, Person, public_seed, encode, digest

env = last.env
TRAIN = ('keep','split','unanimous','both','pulse3','pulse7','split3','unanimous7')
BRANCHES = ('keep','noise','split','unanimous','both','return')
NETWORKS = ('full','own','untimed','timing')
METHODS = (*NETWORKS,'table','latest','bayes')
KEYS = [15,37,72,79,88,93,12,28,54,66,8,19,46,58]
CONTROL = [2,3,2,3]
COLUMNS = ('all','window','prior','other','same','unchanged','changed','fix','harm')


def guard():
    last.guard()
    if (HERE/'STOP').exists():
        raise RuntimeError('STOP')


def worlds(seeds):
    return [last.extend(w) for w in env.worlds(seeds)]


def ledger(ws, mode, branches):
    q = np.array([w['query'] if mode=='alternate' else w['order'] for w in ws])
    votes = np.array([w['votes'] for w in ws])
    k = (np.ptp(votes,axis=-1)>0).astype(int)
    m = (votes.sum(-1)>1).astype(int)
    y = np.array([w['keep'] for w in ws])
    cuts = np.array([w['cut'] for w in ws])
    for i,b in enumerate(branches):
        if b in ('keep','noise'):
            continue
        start = cuts[i]
        stop = start+5 if b=='return' else start+int(b[-1]) if b[-1].isdigit() else 32
        where = k[i,start:stop]
        flip = where==1 if b.startswith('split') else where==0 if b.startswith('unanimous') else True
        y[i,start:stop] ^= flip
    ix = np.arange(len(ws))[:,None],np.arange(32),q
    hit = (m[ix]==y[ix]).astype(int)
    for i,b in enumerate(branches):
        if b=='noise':
            hit[i,cuts[i]] ^= 1
    return q,k,m,y,k[ix],hit,cuts


def records(k,hit):
    # Newest first. -1 is padding. Never read outcomes later than t-3.
    n,t = k.shape
    log = np.full((n,t,8),-1,dtype=np.int8)
    for age in range(8):
        limit = t-3-age
        log[:,age+3:,age] = 2*k[:,:limit]+hit[:,:limit]
    return log


def features(log, target):
    log = log.reshape(-1,8)
    target = target.ravel()
    x = np.zeros((len(log),17),dtype=np.int8)
    x[:,0] = 2*target-1
    for other in (0,1):
        take = (log>=0) & ((log//2)==(target[:,None]^other))
        rank = take.cumsum(1)
        a,b = np.where(take & (rank<=4))
        col = 4*other+rank[a,b]
        x[a,col] = 2*(log[a,b]%2)-1
        x[a,col+8] = 8-b
    return x


def inputs(raw, method):
    x = raw.astype(float)
    x[:,9:] /= 8
    if method in ('own','timing'):
        x[:,5:9] = 0
    if method=='own':
        x[:,13:] = 0
    if method=='untimed':
        x[:,9:] = 0
    return x


def loss_grad(params,x,y,w):
    a,b,v,c = params
    hidden = np.tanh(x@a+b)
    logits = hidden@v+c
    delta = (w/(1+np.exp(-logits))-y)/w.sum()
    dh = (delta[:,None]*v)*(1-hidden**2)
    loss = (w@np.logaddexp(0,logits)-y@logits)/w.sum()+.00005*((a*a).sum()+v@v)
    return float(loss),[x.T@dh+.0001*a, dh.sum(0), hidden.T@delta+.0001*v, np.array([delta.sum()])]


def train(raw,hit,method):
    # Compress exactly duplicate inputs. Each selected probe retains equal weight.
    x,idx,w = np.unique(inputs(raw,method),axis=0,return_inverse=True,return_counts=True)
    y = np.bincount(idx.ravel(),weights=hit.ravel())
    assert w.sum()==24576
    rng = np.random.default_rng(1172)
    p = [rng.normal(0,.22,(17,16)),np.zeros(16),rng.normal(0,.22,16),np.zeros(1)]
    m,v = [[np.zeros_like(a) for a in p] for _ in range(2)]
    start,g = loss_grad(p,x,y,w)
    d = [rng.normal(size=a.shape) for a in p]
    plus,minus = [loss_grad([a+eps*z for a,z in zip(p,d)],x,y,w)[0] for eps in (1e-5,-1e-5)]
    error = abs((plus-minus)/2e-5-sum((a*z).sum() for a,z in zip(g,d)))
    assert error<1e-7
    for t in range(1,161):
        if t%32==0:
            guard()
        _,grad = loss_grad(p,x,y,w)
        for i,gi in enumerate(grad):
            m[i] = .9*m[i]+.1*gi
            v[i] = .999*v[i]+.001*gi*gi
            p[i] -= .02*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.999**t))+1e-8)
    return dict(weights=[a.tolist() for a in p],gradient=float(error),distinct=len(w),
                loss=[start,loss_grad(p,x,y,w)[0]],bytes=sum(a.nbytes for a in p))


def fit():
    ws = worlds(range(220000,220768))
    q,_,_,_,k,h,_ = ledger(ws,'alternate',list(TRAIN)*96)
    raw = features(records(k,h),k)
    result = dict(probes=digest([q.tolist(),k.tolist(),h.tolist()]),bayes=last.read(last.PRIOR/'results/report.json')['fit']['bayes'])
    times = {}
    for method in NETWORKS:
        start = time.perf_counter()
        result[method] = train(raw,h,method)
        times[method] = time.perf_counter()-start
    start = time.perf_counter()
    table = {}
    for row,y in zip(raw,h.ravel()):
        entry = table.setdefault(row.tobytes().hex(),[0,0])
        entry[int(y)] += 1
    result['table'] = table
    times['table'] = time.perf_counter()-start
    return result,times


def predict(raw,fit,method):
    a,b,v,c = [np.array(x) for x in fit[method]['weights']]
    z = np.tanh(inputs(raw,method)@a+b)@v+c
    return 1/(1+np.exp(-z))


def baseline(k,h,grid):
    hazard,noise = grid
    n = len(k)
    chosen = np.ones((n,32,2),bool)
    bayes = chosen.copy()
    p = np.full((n,2),.5)
    last_time = np.zeros((n,2),int)
    for t in range(3,32):
        j = t-3
        ix = np.arange(n),k[:,j]
        chosen[:,t] = chosen[:,t-1]
        chosen[:,t][ix] = h[:,j]
        prior = .5+(p[ix]-.5)*(1-2*hazard)**(j-last_time[ix])
        a = np.where(h[:,j],1-noise,noise)
        p[ix] = prior*a/(prior*a+(1-prior)*(1-a))
        last_time[ix] = j
        bayes[:,t] = p>=.5
    return chosen,bayes


def evaluate(k,h,fit):
    log = records(k,h)
    shape = (*k.shape,2)
    target = np.broadcast_to(np.arange(2),shape)
    expanded = np.repeat(log[:,:,None,:],2,axis=2).reshape(-1,8)
    raw = features(expanded,target)
    probabilities = {m:predict(raw,fit,m) for m in NETWORKS}
    states = {m:(probabilities[m]>=.5).reshape(shape) for m in NETWORKS}
    lookup = [fit['table'].get(x.tobytes().hex()) for x in raw]
    states['table'] = np.array([pair[1]>=pair[0] if pair else x[1]>=0 for pair,x in zip(lookup,raw)]).reshape(shape)
    states['latest'],states['bayes'] = baseline(k,h,fit['bayes'])
    # Only intervene on delivered symbols. Never touch evaluation labels.
    alt = raw.copy()
    alt[:,5:9] *= -1
    other = predict(alt,fit,'full')
    swappable = (expanded[:,1:]>=0)&(expanded[:,:-1]//2!=expanded[:,1:]//2)
    a = np.flatnonzero(swappable.any(1))
    b = swappable[a].argmax(1)
    shuffled = expanded.copy()
    shuffled[a,b],shuffled[a,b+1] = expanded[a,b+1],expanded[a,b]
    swapped = features(shuffled,target)
    assert np.array_equal(raw[:,:9],swapped[:,:9])
    order = predict(swapped,fit,'full')
    def changes(test,mask):
        original = probabilities['full']
        return [int(mask.sum()),int(((original>=.5)!=(test>=.5)).sum()),float(abs(original-test).max())]
    probes = dict(other=changes(other,(raw[:,5]!=0)),order=changes(order,swappable.any(1)),
                  unseen=sum(v is None for v in lookup))
    return log,states,probes


def score(k,m,y,cuts,branch,selected,states):
    start = cuts+(5 if branch=='return' else 3 if branch=='noise' else 0)
    t = np.arange(32)[None,:,None]
    window = (t>=start[:,None,None]) & (t<start[:,None,None]+8)
    informative = np.ones_like(selected,bool)
    if branch in ('split','unanimous'):
        informative = selected==int(branch=='split')
    elif branch=='noise':
        informative = np.arange(32)==cuts[:,None]
    elif branch=='keep':
        informative[:] = False
    begin = cuts if branch=='noise' else start
    informative &= np.arange(32)>=begin[:,None]
    arrivals = np.zeros((*selected.shape,2),bool)
    arrivals[:,3:] = np.logical_or.accumulate((selected[:,:29,None]==np.arange(2)) & informative[:,:29,None],axis=1)
    seen = arrivals.any(2,keepdims=True)
    own = np.take_along_axis(arrivals,k,axis=2)
    unchanged = k!=int(branch=='split') if branch in ('split','unanimous') else np.zeros_like(k,bool)
    wrong = {name: (m ^ ~np.take_along_axis(a,k,axis=2))!=y for name,a in states.items()}
    def count(mask):
        return mask.sum((1,2))
    rows = {}
    for name,bad in wrong.items():
        rows[name] = np.column_stack([count(bad),count(bad&window),count(bad&window&~seen),
                     count(bad&window&seen&~own),count(bad&window&own),count(bad&window&unchanged),
                     count(bad&window&~unchanged),count(bad&window&~wrong['full']),count(~bad&window&wrong['full'])])
        assert np.all(rows[name][:,1]==rows[name][:,2:5].sum(1))
    sizes = [int(np.broadcast_to(window&~seen,k.shape).sum()),int((window&seen&~own).sum()),
             int((window&own).sum()),int((window&unchanged).sum())]
    return rows,sizes,seen[:,:,0]


def snapshot(p):
    state = p.state()
    return dict(state=state,sha=digest(state))


def unpack(p):
    vals = p.directions(KEYS).tolist()
    assert vals[10:]==CONTROL
    length = 4*vals[8]+vals[9]
    assert length<=8 and not any(vals[length:8])
    return vals[:length]


def live(seed,kind,majority,selected,hits,fit,log,reference):
    b = Backbone(public_seed(seed))
    p = Person('core',seed,b)
    p.lesson(KEYS,[0]*10+CONTROL)
    trace = [snapshot(p)]
    errors = mismatch = 0
    for t in range(32):
        guard()
        mem = unpack(p)
        if t>=3:
            j = t-3
            mem = [2*int(selected[j])+int(hits[j])]+mem[:7]
            p.lesson(KEYS[:10],mem+[0]*(8-len(mem))+list(divmod(len(mem),4)))
        mem = unpack(p)
        buf = np.array(mem+[-1]*(8-len(mem)),dtype=np.int8)
        errors += int(not np.array_equal(buf,log[t]))
        raw = features(np.stack([buf,buf]),np.arange(2))
        accept = predict(raw,fit,'full')>=.5
        answers = majority[t] ^ ~accept[kind[t]]
        mismatch += int(np.count_nonzero(answers!=(majority[t] ^ ~reference[t,kind[t]])))
        trace.append(dict(**snapshot(p),memory=mem,accept=accept.tolist(),answers=answers.tolist()))
    return dict(seed=seed,keys=KEYS,trace=trace,errors=errors,mismatch=mismatch,shared=b.size+b.index_size,
                personal=p.gate.nbytes+p.places.nbytes)


def summarize(rows,probes,n,core):
    totals = {key:{m:a.sum(0).tolist() for m,a in group.items()} for key,group in rows.items()}
    index = np.random.default_rng(1172).integers(n,size=(5000,n))
    tests, gates, primary = {},{},{}
    for mode in ('alternate','random'):
        v = {m:sum(rows[mode+'/'+b][m][:,3:5].sum(1) for b in ('both','return')) for m in METHODS}
        primary[mode] = {m:int(x.sum()) for m,x in v.items()}
        for m in METHODS[1:]:
            diff = v['full']-v[m]
            ci = np.quantile(diff[index].mean(1),[.025,.975]).tolist()
            tests[mode+'/'+m] = dict(diff=int(diff.sum()),ci=ci,wins=int((diff<0).sum()),ties=int((diff==0).sum()))
            if mode=='alternate':
                gates['less/'+m] = ci[1]<0
    for branch,j in [('keep',0),('noise',1),('split',5),('unanimous',5)]:
        table = totals['alternate/'+branch]
        gates[branch] = table['full'][j]<=table['own'][j]
    for name in ('other','order'):
        gates[name] = sum(v[name][1] for key,v in probes.items() if key.startswith('alternate/'))>0
    gates['core'] = core['mismatch']==core['errors']==0
    return dict(totals=totals,primary=primary,tests=tests,gates=gates,passed=all(gates.values()) if n>1 else None)


def main(dest,pilot):
    guard()
    dest.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    trained,times = fit()
    seeds = [220999] if pilot else list(range(221000,221128))
    ws = worlds(seeds)
    scores,probes,sizes = {},{},{}
    with (dest/'events.jsonl.gz').open('xb') as file,gzip.GzipFile(filename='',mode='wb',fileobj=file,mtime=0) as f:
        for w in ws:
            f.write(encode(w)+b'\n')
        for mode in ('alternate','random'):
            for branch in BRANCHES:
                guard()
                key = mode+'/'+branch
                q,k,m,y,selected,hits,cuts = ledger(ws,mode,[branch]*len(ws))
                log,states,probes[key] = evaluate(selected,hits,trained)
                for j in (0,9,17,29):
                    altered = hits.copy()
                    altered[:,j:] ^= 1
                    assert np.array_equal(records(selected,altered)[:,:j+3],log[:,:j+3])
                    for check,original in zip(baseline(selected,altered,trained['bayes']),('latest','bayes')):
                        assert np.array_equal(check[:,:j+3],states[original][:,:j+3])
                scores[key],sizes[key],seen = score(k,m,y,cuts,branch,selected,states)
                if branch=='keep':
                    base,order = states,q
                if branch=='both':
                    sustained = states
                assert np.array_equal(q,order)
                for method in METHODS:
                    compare = sustained if branch=='return' else base
                    assert np.array_equal(states[method][~seen],compare[method][~seen])
                if key=='alternate/return':
                    demo = live(seeds[0],k[0],m[0],selected[0],hits[0],trained,log[0],states['full'][0])
                    env.write(dest/'core.json',demo)
                for i,s in enumerate(seeds):
                    packed = np.packbits(np.array([states[name][i] for name in METHODS]).reshape(len(METHODS),64),axis=1,bitorder='little')
                    f.write(encode([key,s,q[i].tolist(),hits[i,:29].tolist(),packed.tolist(),
                                    {name:scores[key][name][i].tolist() for name in METHODS}])+b'\n')
    report = summarize(scores,probes,len(ws),demo)
    paths = [HERE/p for p in ('PLAN.md','run1172.py','audit.py')]+[Path(last.__file__),last.PRIOR/'results/report.json']
    src = last.read(last.PRIOR/'results/report.json')['sources']
    paths += [last.PRIOR/'length.py']+[(ROOT/p if (ROOT/p).is_file() else ROOT/'github_core'/p) for p in src if not p.endswith(('audit.py','PLAN.md'))]
    report.update(fit=trained,train_seconds=times,seconds=time.perf_counter()-start,sizes=sizes,probes=probes,
                  seeds=seeds,methods=METHODS,columns=COLUMNS,python=sys.version.split()[0],numpy=np.__version__,
                  sources={p.relative_to(ROOT).as_posix():env.prev.base.twins.prev.sha(p) for p in paths})
    env.write(dest/'report.json',report)
    print('worlds',len(seeds),'core',demo['errors'],demo['mismatch'],'passed',report['passed'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args()
    main(args.dest,args.pilot)
