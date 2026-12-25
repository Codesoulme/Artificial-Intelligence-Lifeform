"""Chronological replay with independent arithmetic, episode checks and cross-process restart."""
import gzip
import itertools as it
import json
import math
from pathlib import Path
import sys
import run1178 as run
import numpy as np
from journey import Person, Backbone, public_seed, record, world, digest, encode

EDGES = [(a,b) for a in range(6) for b in range(a+1,6)]
E = {(a,b):j for j,pair in enumerate(EDGES) for a,b in (pair,pair[::-1])}
NEIGH = [[j for j,e in enumerate(EDGES) if len(set(pair)&set(e))==1] for pair in EDGES]
ARMS = ['stable','switch','return']
METHODS = ['graph','explore','local','continuous','frozen','legacy','frequency','random','shuffle','given']


def raw_pairs(replies):
    return [int(replies[i]==replies[j]) if i in replies and j in replies else -1 for i,j in EDGES]


def verify_fit(fit):
    legacy = json.loads((run.PRIOR/'results/report.json').read_bytes())['fit']
    assert fit['legacy']=={k:legacy[k] for k in ('rule','rates')}
    logs = []
    for i in range(512):
        s = run.scene(232000+i,ARMS[i%3])
        logs.append([raw_pairs({j:v[j] for j in (range(6) if t<4 else s['order'][t-4][:3])}) for t,v in enumerate(s['reports'])])
    assert fit['training']==dict(log=digest(logs),flips=512*108,receipts=512*132,targets=512*168)
    arr = np.array(logs).transpose(1,0,2)
    for mode in ('graph','local'):
        for point,w in [('start',[1.,0.,.2,-.4,0.,0.,0.,.5,.85]),('end',fit[mode]['weights'])]:
            h = np.ones((512,15))/15
            loss = 0.
            for obs in arr:
                prob = 1/(1+np.exp(-w[7]*h-w[8]))
                loss -= np.log(prob[obs==1]).sum()+np.log(1-prob[obs==0]).sum()
                update = w[6]+w[0]*h+np.where(obs==1,w[2],np.where(obs==0,w[3],0))
                if mode=='graph':
                    g = w[1]*h+np.where(obs==1,w[4],np.where(obs==0,w[5],0))
                    update += g[:,NEIGH].mean(axis=2)
                h = np.tanh(update)
            assert abs(loss/(512*168)-fit[mode][point][0])<1e-10 and fit[mode][point][1]<1e-7


def update(h,receipts,w,mode):
    if mode=='legacy':
        return [w[z+4*int(receipts[i]==receipts[j])] if i in receipts and j in receipts else z for (i,j),z in zip(EDGES,h)]
    if mode=='frequency':
        return [(a+int(receipts[i]==receipts[j]),b+1) if i in receipts and j in receipts else (a,b) for (i,j),(a,b) in zip(EDGES,h)]
    if mode in ('random','given'):
        return h
    raw = raw_pairs(receipts)
    adj = [w[1]*x+(w[4] if z==1 else w[5] if z==0 else 0) for x,z in zip(h,raw)]
    result = []
    for idx,(x,z) in enumerate(zip(h,raw)):
        drive = w[0]*x+w[6]+(w[2] if z==1 else w[3] if z==0 else 0)
        if mode!='local':
            drive += sum(adj[k] for k in NEIGH[idx])/8
        v = math.tanh(drive)
        result.append(v if mode=='continuous' else round((v+1)*7.5)/7.5-1)
    return result


def select(h,order,w,mode='graph',info=None):
    if mode=='random' or (mode=='explore' and info['coin']):
        return order[:3]
    if mode=='given':
        costs = [int(info['groups'][a]==info['groups'][b]) for a,b in EDGES]
    elif mode=='legacy':
        costs = [round(1e6*info['rates'][x]) for x in h]
    elif mode=='frequency':
        costs = [round(1e6*a/b) for a,b in h]
    else:
        costs = [round(1e6/(1+math.exp(-w[7]*x-w[8]))) for x in h]
        if mode=='shuffle':
            p = info['perm']
            costs = [costs[E[p[a],p[b]]] for a,b in EDGES]
    def price(triple):
        a,b,c = triple
        return costs[E[a,b]]+costs[E[a,c]]+costs[E[b,c]]
    return list(min(it.combinations(order,3),key=price))


def encode_state(h):
    return [round((v+1)*7.5) for v in h]


def replay(s,mode,episode,fit):
    q,v,z = episode[:3]
    assert len(q)==len(v)==36 and len(z)==15
    h = [1/15]*15
    w = fit['local' if mode=='local' else 'graph']['weights']
    if mode=='legacy':
        w = fit['legacy']['rule']
        h = [1]*15
    if mode=='frequency':
        h = [(1,2)]*15
    for r in s['reports'][:4]:
        h = update(h,dict(enumerate(r)),w,mode)
    actual = s['initial'].copy()
    truth = actual.copy()
    counts = [0]*15
    start,length = {'stable':(0,36),'switch':(s['cut'],18),'return':(s['cut']+10,10)}[s['arm']]
    for t in range(36):
        if mode=='graph':
            assert episode[3][t]==encode_state(h)
        info = dict(coin=s['coins'][t],perm=s['perm'],groups=s['groups'][t+4],rates=fit['legacy']['rates'])
        choice = select(h,s['order'][t],w,mode,info)
        assert q[t]==choice,(s['seed'],s['arm'],mode,t,choice,q[t])
        reply = {a:s['reports'][t+4][a] for a in choice}
        assert list(reply.values())==v[t]
        if mode!='frozen':
            h = update(h,reply,w,mode)
        j,new = s['messages'][t]
        assert new!=truth[j]
        correct = s['truth'][t]
        accepted = sorted(reply.values())[1]
        error = accepted!=correct
        counts[10] += error
        if start<=t<start+length:
            duplicate = len({info['groups'][a] for a in choice})<3
            early = t-start<6
            counts[0] += error and accepted
            counts[1] += error and not accepted
            counts[2] += error
            counts[3] += duplicate
            counts[4 if early else 5] += error
            counts[6 if early else 7] += duplicate
            counts[11+correct] += 1
            counts[13] += actual[j]==new
            counts[14] += error and accepted and actual[j]!=new
        if correct:
            truth[j] = new
        if accepted:
            actual[j] = new
        counts[9] = sum(x!=y for x,y in zip(actual,truth))
        counts[8] += counts[9]
    assert counts==z,(s['seed'],mode,z,counts)
    if mode=='graph':
        assert episode[3][-1]==encode_state(h)
    return counts


def digits(values):
    return [d for x in values for d in divmod(x,4)]


def read_state(p,loc):
    d = p.directions(loc).tolist()
    return [(4*a+b)/7.5-1 for a,b in zip(d[:30:2],d[1:30:2])],d


def physical(s,arm,trace,fit,event):
    seed = s['seed']
    scene = world(seed)
    keys = scene['keys']
    loc = [j for j in range(96) if j not in keys][:31]
    base = Backbone(public_seed(seed)) if arm=='core' else None
    w = fit['graph']['weights']
    q,hits,_,states = event
    assert len(trace)==42 and trace[22]['step']=='pending'
    assert trace[22]['proposal']==s['messages'][18] and trace[22]['query']==q[18]
    actual = s['initial'].copy()
    writes = 0
    for n,row in enumerate(trace):
        p = Person.restore(row['state'],row['sha256'],arm,seed,base)
        assert all(row[k]==v for k,v in record(p,scene,row['step']).items())
        if n>0:
            assert row['state']['gate']==trace[1]['state']['gate']
        if n>=3:
            u = n-3-int(n>=22)-int(n==41)
            allowed = set(loc) if n<41 else set(keys[8:])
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
        previous = p.places
    pending = trace[22]
    p = Person.restore(pending['state'],pending['sha256'],arm,seed,base)
    mem,raw = read_state(p,loc)
    assert select(mem,s['order'][18],w)==pending['query']
    for t in range(18,36):
        mem,raw = read_state(p,loc)
        choice = pending['query'] if t==18 else select(mem,s['order'][t],w)
        answers = [raw[-1] if k==0 and t==18 else s['reports'][t+4][a] for k,a in enumerate(choice)]
        next_state = update(mem,dict(zip(choice,answers)),w,'graph')
        new = digits(encode_state(next_state))+[2]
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
                personal=trace[-1]['parameter_bytes'],snapshot=len(encode(pending)),resumed=18,changed= writes if arm=='core' else None)


def audit(dest):
    r = json.loads((dest/'report.json').read_bytes())
    seeds = r['seeds']
    assert seeds in ([232999],list(range(233000,233128)))
    fit = r['fit']
    verify_fit(fit)
    core = json.loads((dest/'core.json').read_bytes())
    rows,proof,prefix = {},{},{}
    with gzip.open(dest/'events.jsonl.gz','rt') as stream:
        for arm in ARMS:
            for seed in seeds:
                run.guard()
                s,results = json.loads(next(stream))
                assert s==run.scene(seed,arm) and set(results)==set(METHODS)
                assert 8<=s['cut']<=16 and sum(s['truth'])==18
                for m,event in results.items():
                    z = replay(s,m,event,fit)
                    rows.setdefault(arm+'/'+m,[]).append(z)
                    for ref,stop in [('stable',s['cut']),('switch',s['cut']+10)]:
                        if arm==ref:
                            prefix[seed,m,ref] = event[0][:stop+1],event[1][:stop]
                        elif ARMS.index(arm)>ARMS.index(ref) and m!='given':
                            assert prefix[seed,m,ref]==(event[0][:stop+1],event[1][:stop])
                if seed==seeds[0] and arm=='switch':
                    for mode in ('core','gate_table'):
                        proof[mode] = physical(s,mode,core[mode],fit,results['graph'])
                    assert all(x['rules']==y['rules'] and x['places']==y['places'] for x,y in zip(core['core'][1:],core['gate_table'][1:]) if x['step']=='continue')
        assert not stream.read()
    totals = {k:list(map(sum,zip(*v))) for k,v in rows.items()}
    assert totals==r['totals'] and r['primary']=={k:v[2] for k,v in totals.items()}
    draws = np.random.default_rng(1178).integers(len(seeds),size=(5000,len(seeds)))
    tests = {}
    for key,v in rows.items():
        b,m = key.split('/')
        if m!='graph':
            diff = np.array([x[2]-y[2] for x,y in zip(rows[b+'/graph'],v)])
            tests[key] = dict(diff=int(sum(diff)),wins=int((diff<0).sum()),ties=int((diff==0).sum()),ci=np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist())
    assert tests==r['tests']
    gates = {m:tests['switch/'+m]['ci'][1]<0 for m in ('random','frozen','legacy','frequency')}
    a,b = totals['switch/graph'],totals['switch/legacy']
    gates.update(wrong=a[0]<b[0],miss=a[1]<b[1])
    for arm in ('stable','return'):
        gates[arm] = totals[arm+'/graph'][2]<=totals[arm+'/legacy'][2]
    assert gates==r['gates'] and r['passed']==(all(gates.values()) if len(seeds)>1 else None)
    result = dict(physical=proof,core_pass=all(v['novel']==v['retained']==32 and v['continued']==2 for v in proof.values()))
    result['overall'] = (result['core_pass'] and r['passed']) if len(seeds)>1 else None
    path = dest/'intervention.json'
    if path.exists():
        assert json.loads(path.read_bytes())==result
    else:
        run.prev.save(path,result)
    print('verified',len(seeds)*30,'trajectories and two restarts',result)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
