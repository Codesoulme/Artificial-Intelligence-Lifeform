"""T1173. Fit a query policy on random probe logs and isolate its effect from readout."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = HERE.parent/'timing_1172'
sys.path.insert(0,str(PREVIOUS))
import run1172 as prev
import numpy as np
from person import Backbone, Person, public_seed, encode, digest

POLICIES = ('probe','alternate','local','oldest','random','uncapped')
READERS = ('own','full','latest')
ARMS = ('keep','noise','split','unanimous','both','return')
COLUMNS = ('all','window','five','unaffected','miss','delay_sum','reached','split_queries',
           'rescued','injured','before_evidence','after_evidence','classified_misses','before_questions')


def guard():
    prev.guard()
    if (HERE/'STOP').exists():
        raise RuntimeError('STOP')


def bases():
    f = prev.last.read(PREVIOUS/'results/report.json')['fit']
    return {m:f[m] for m in ('own','full')}


def signals(log,pending,kinds,fit):
    # At selection time only two probes are pending. Their outcomes do not enter here.
    n = len(log)
    c = np.broadcast_to(np.arange(2),(n,2))
    raw = prev.features(np.repeat(log,2,axis=0),c)
    own,full = (prev.predict(raw,fit,m).reshape(n,2) for m in ('own','full'))
    memory = raw.reshape(n,2,17)
    older = memory[:,:,5]*memory[:,:,6]<0
    conflict = memory[:,:,1]*np.where(own>=.5,1,-1)<0
    recent = np.concatenate([pending,log//2],axis=1)
    age = np.where(recent[:,None,:]==c[:,:,None],np.arange(1,11),10).min(2)
    wait1 = pending[:,:1]==c
    wait2 = pending[:,1:]==c
    share = (kinds[:,:,None]==c[:,None,:]).mean(1)
    uncertainty = 1-abs(2*own-1)
    common = np.stack((c,share,wait1,wait2,age/10,own,uncertainty,conflict),axis=2)
    cross = np.stack((abs(own-full),(own>=.5)!=(full>=.5),1-abs(2*full-1),older),axis=2)
    return common,cross,age,own,full


def design(common,cross):
    x = common if cross is None else np.concatenate([common,cross],axis=2)
    count = common[:,:,2:4].sum(2,keepdims=True)
    return np.concatenate([np.ones_like(count),x,x*count],axis=2)


def fit_policy():
    trained = bases()
    ws = prev.worlds(range(222000,222768))
    q,k,_,_,sel,hit,_ = prev.ledger(ws,'random',list(prev.TRAIN)*96)
    logs = prev.records(sel,hit)
    reward = np.zeros((len(ws),26),int)
    for offset in range(4):
        guard()
        part = slice(3+offset,29+offset)
        actual = logs[:,part].reshape(-1,8)
        masked = actual.copy()
        masked[:,offset] = -1
        def mistakes(x):
            p = prev.predict(prev.features(x,sel[:,part]),trained,'own')
            return ((p.reshape(reward.shape)>=.5)!=hit[:,part]).astype(int)
        reward += mistakes(masked)-mistakes(actual)
    padded = np.pad(sel,((0,0),(2,0)),constant_values=-1)
    pending = np.stack([padded[:,1:27],padded[:,:26]],axis=2)
    common,cross,*_ = signals(logs[:,:26].reshape(-1,8),pending.reshape(-1,2),k[:,:26].reshape(-1,4),trained)
    trained['features'] = ['kind','share','pending1','pending2','age/10','own','uncertainty','conflict',
                           'gap','disagree','full_uncertainty','other_conflict']
    trained['training'] = dict(probes=digest([q.tolist(),sel.tolist(),hit.tolist()]),returns=digest(reward.tolist()),
        histogram=np.bincount(reward.ravel()+4,minlength=9).tolist())
    for name,extra in [('local',None),('probe',cross)]:
        x = design(common,extra)[np.arange(reward.size),sel[:,:26].ravel()]
        penalty = np.eye(x.shape[1])*8
        penalty[0,0] = 0
        coef = np.linalg.solve(x.T@x+penalty,x.T@reward.ravel())
        trained[name] = dict(coef=coef.tolist(),mse=float(np.mean((x@coef-reward.ravel())**2)))
    return trained


def choose(priority,kinds,first):
    # Each row is a pair of scores. A public cyclic ordering breaks all ties.
    order = (first[:,None]+np.arange(4))%4
    rank = np.take_along_axis(priority,np.take_along_axis(kinds,order,axis=1),axis=1)
    return order[np.arange(len(order)),rank.argmax(1)]


def decide(log,pending,kinds,first,t,policy,trained):
    common,cross,age,own,full = signals(log,pending,kinds,trained)
    def rank(model,features,cap=True):
        value = design(common,features)@np.array(trained[model]['coef'])
        if cap:
            value = np.where((age.max(1)>=4)[:,None],age,value)
        return choose(value,kinds,first)
    if policy=='oldest':
        q = choose(age,kinds,first)
    elif policy=='random':
        q = first
    elif policy=='alternate':
        q = choose(np.broadcast_to(np.array([1-t%2,t%2]),age.shape),kinds,first)
    elif policy=='local':
        q = rank('local',None)
    else:
        q = rank('probe',cross,policy=='probe')
    diag = None
    if policy=='probe':
        neutral = np.zeros_like(cross)
        neutral[:,:,2] = common[:,:,6]
        diag = np.column_stack((rank('local',None),rank('probe',neutral),rank('probe',cross,False),
                                age.max(1)>=4))
    return q,own>=.5,full>=.5,diag


def simulate(k,majority,y,cuts,order,branch,policy,trained):
    n = len(k)
    ix = np.arange(n)
    log = np.full((n,8),-1,dtype=np.int8)
    pending = np.full((n,2),-1,int)
    q = np.empty((n,32),int)
    selected = q.copy()
    arrivals = np.empty((n,29),int)
    accept = {m:np.ones((n,32,2),bool) for m in READERS}
    diagnostics = []
    for t in range(32):
        if t>=3:
            j = t-3
            keys = ix,j,q[:,j]
            bit = ((majority[keys]==y[keys])^((branch=='noise')&(j==cuts))).astype(int)
            arrivals[:,j] = bit
            log[:,1:] = log[:,:-1].copy()
            log[:,0] = selected[:,j]*2+bit
            accept['latest'][:,t] = accept['latest'][:,t-1]
            accept['latest'][ix,t,selected[:,j]] = bit
        choice,own,full,diag = decide(log,pending,k[:,t],order[:,t],t,policy,trained)
        q[:,t] = choice
        selected[:,t] = k[ix,t,choice]
        accept['own'][:,t] = own
        accept['full'][:,t] = full
        pending[:,1] = pending[:,0]
        pending[:,0] = selected[:,t]
        if diag is not None:
            diagnostics.append(diag)
    if policy not in ('probe','alternate'):
        accept = {'own':accept['own']}
    return q,arrivals,selected,accept,np.stack(diagnostics,axis=1) if diagnostics else None


def score(k,m,y,cut,arm,selected,value,ref):
    n = len(k)
    tick = np.arange(32)[None,:,None]
    start = cut+(5 if arm=='return' else 3 if arm=='noise' else 0)
    rel = tick-start[:,None,None]
    window = (rel>=0)&(rel<8)
    five = (rel>=3)&(rel<8)
    unchanged = k!=int(arm=='split') if arm in ('split','unanimous') else np.zeros_like(k,bool)
    affected = np.zeros((n,2),bool)
    if arm in ('split','unanimous'):
        affected[:,int(arm=='split')] = True
    if arm in ('both','return'):
        affected[:] = True
    relevant = (selected[:,:,None]==np.arange(2)) & affected[:,None,:] & (rel>=0)
    delivered = np.zeros((n,32,2),bool)
    delivered[:,3:] = np.logical_or.accumulate(relevant[:,:29],axis=1)
    observed = np.take_along_axis(delivered,k,axis=2)
    active = np.take_along_axis(np.broadcast_to(affected[:,None],delivered.shape),k,axis=2)
    known = delivered.any(2,keepdims=True)
    first = np.where(delivered,rel,32).min(1)
    reached = affected & (first<8)
    bad = (m ^ ~np.take_along_axis(value,k,axis=2))!=y
    def count(z):
        return z.sum((1,2))
    result = np.column_stack([count(bad),count(bad&window),count(bad&five),count(bad&unchanged&window),
        (affected&~reached).sum(1),np.where(reached,first,0).sum(1),reached.sum(1),selected.sum(1),
        count(five&bad&~ref),count(five&~bad&ref),count(five&bad&~known),count(five&bad&known),
        count(five&bad&active&~observed),count(five&active&~observed)])
    assert np.array_equal(result[:,2],result[:,10]+result[:,11])
    return result


def live(w,k,m,y,trained):
    seed = w['seed']
    b = Backbone(public_seed(seed))
    p = Person('core',seed,b)
    p.lesson(prev.KEYS,[0]*10+prev.CONTROL)
    queue = []
    def state():
        return dict(**prev.snapshot(p),pending=queue.copy(),combined=digest([p.state(),queue]))
    trace = [state()]
    for t in range(32):
        guard()
        receipt = None
        if t>=3:
            j,q,c,v = queue.pop(0)
            assert j==t-3
            bit = int(v==y[j,q])
            receipt = [j,q,bit]
            mem = [2*c+bit]+prev.unpack(p)[:7]
            p.lesson(prev.KEYS[:10],mem+[0]*(8-len(mem))+list(divmod(len(mem),4)))
        mem = prev.unpack(p)
        log = np.array([mem+[-1]*(8-len(mem))],dtype=np.int8)
        pending = np.array([[z[2] for z in reversed(queue)]+[-1]*(2-len(queue))])
        ix,own,_,_ = decide(log,pending,k[t:t+1],np.array([w['order'][t]]),t,'probe',trained)
        answers = m[t] ^ ~own[0,k[t]]
        q = int(ix[0])
        queue.append([t,q,int(k[t,q]),int(m[t,q])])
        trace.append(dict(**state(),receipt=receipt,q=q,answers=answers.tolist(),accept=own[0].tolist()))
    return dict(seed=seed,trace=trace,personal=p.gate.nbytes+p.places.nbytes,shared=b.size+b.index_size)


def summary(rows,diag,demo,n):
    totals = {key:v.sum(0).tolist() for key,v in rows.items()}
    names = [k.split('/',1)[1] for k in rows if k.startswith('keep/')]
    primary = {m:sum(rows[b+'/'+m][:,2] for b in ARMS[2:]) for m in names}
    miss = {m:sum(totals[b+'/'+m][4] for b in ARMS[2:]) for m in names}
    draws = np.random.default_rng(1173).integers(n,size=(5000,n))
    tests,gates = {},{}
    for method in names[1:]:
        diff = primary['probe/own']-primary[method]
        ci = np.quantile(diff[draws].mean(1),[.025,.975]).tolist()
        tests[method] = dict(diff=int(diff.sum()),ci=ci,wins=int((diff<0).sum()),ties=int((diff==0).sum()))
        if method in ('alternate/own','local/own','oldest/own','alternate/full','alternate/latest'):
            gates[method] = ci[1]<0
    for b,j in [('keep',0),('noise',1),('split',3),('unanimous',3)]:
        gates[b] = totals[b+'/probe/own'][j]<=totals[b+'/alternate/own'][j]
    gates['coverage'] = miss['probe/own']<=miss['alternate/own']
    gates['intervention'] = sum(x[1] for x in diag.values())>0
    gates['core'] = demo['mismatch']==0
    return dict(primary={m:int(x.sum()) for m,x in primary.items()},miss=miss,totals=totals,tests=tests,
                gates=gates,passed=all(gates.values()) if n>1 else None)


def main(dest,pilot):
    guard()
    dest.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    trained = fit_policy()
    train_time = time.perf_counter()-start
    seeds = [222999] if pilot else list(range(223000,223128))
    ws = prev.worlds(seeds)
    order = np.array([w['order'] for w in ws])
    rows,diagnostic = {},{}
    with (dest/'events.jsonl.gz').open('xb') as file,gzip.GzipFile(filename='',mode='wb',fileobj=file,mtime=0) as f:
        for w in ws:
            f.write(encode(w)+b'\n')
        for arm in ARMS:
            _,k,m,y,_,_,cut = prev.ledger(ws,'alternate',[arm]*len(ws))
            for policy in POLICIES:
                guard()
                q,ans,sel,accept,diag = simulate(k,m,y,cut,order,arm,policy,trained)
                if policy=='probe':
                    ref = (m ^ ~np.take_along_axis(accept['own'],k,axis=2))!=y
                    diagnostic[arm] = [int((q!=diag[:,:,i]).sum()) for i in range(3)]+[int(diag[:,:,3].sum())]
                    if arm=='return':
                        demo = live(ws[0],k[0],m[0],y[0],trained)
                        expected = m[0] ^ ~np.take_along_axis(accept['own'][0],k[0],axis=1)
                        demo['mismatch'] = sum(int(item['q']!=q[0,t])+int(np.count_nonzero(item['answers']!=expected[t]))
                                               for t,item in enumerate(demo['trace'][1:]))
                        prev.env.write(dest/'core.json',demo)
                prefix = arm+'/'+policy+'/'
                for reader,value in accept.items():
                    rows[prefix+reader] = score(k,m,y,cut,arm,sel,value,ref)
                for i,s in enumerate(seeds):
                    details = {r:[np.packbits(v[i].ravel(),bitorder='little').tolist(),rows[prefix+r][i].tolist()] for r,v in accept.items()}
                    f.write(encode([arm,policy,s,q[i].tolist(),ans[i].tolist(),details,diag[i].tolist() if diag is not None else None])+b'\n')
    report = summary(rows,diagnostic,demo,len(seeds))
    paths = [HERE/name for name in ('PLAN.md','run1173.py','audit.py')]+[Path(prev.__file__),PREVIOUS/'audit.py',PREVIOUS/'results/report.json']
    src = prev.last.read(PREVIOUS/'results/report.json')['sources']
    paths += [(ROOT/p if (ROOT/p).is_file() else ROOT/'github_core'/p) for p in src if not p.startswith('research/timing_1172/')]
    report.update(seeds=seeds,columns=COLUMNS,fit=trained,diag=diagnostic,train_seconds=train_time,
                seconds=time.perf_counter()-start,python=sys.version.split()[0],numpy=np.__version__,
                sources={p.relative_to(ROOT).as_posix():prev.env.prev.base.twins.prev.sha(p) for p in paths})
    prev.env.write(dest/'report.json',report)
    print('worlds',len(ws),'core',demo['mismatch'],'criteria',report['passed'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args()
    main(args.dest,args.pilot)
