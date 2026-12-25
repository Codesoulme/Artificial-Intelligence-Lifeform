"""Independent scalar transition scoring, chronological checks and mid-query restart."""
from collections import Counter
import gzip
import itertools as it
import json
from pathlib import Path
import sys
import run1177 as experiment
import numpy as np
from journey import Person, Backbone, public_seed, record, world, digest, encode

EDGES = [(i,j) for i in range(6) for j in range(i+1,6)]
METHODS = ('learn','freeze','shuffle','random','frequency','given')
ARMS = ('stable','switch','independent','common')


def fit_check(fit):
    patterns = [Counter(),Counter()]
    log = []
    for i in range(512):
        s = experiment.scene(230000+i,'stable')
        symbols = []
        for t,row in enumerate(s['reports']):
            keys = set(range(6) if t<4 else s['order'][t-4][:3])
            symbols.append([int(row[a]==row[b]) if {a,b}<=keys else -1 for a,b in EDGES])
        log.append(symbols)
        for column in zip(*symbols):
            patterns[i//256][tuple(u for u in column if u!=-1)] += 1
    assert digest(log)==fit['log_digest'] and fit['unused']==18432
    rules = []
    for down in it.product(range(4),repeat=4):
        if sorted(down)!=list(down) or any(v>j for j,v in enumerate(down)):
            continue
        for up in it.product(range(4),repeat=4):
            if sorted(up)==list(up) and all(v>=j for j,v in enumerate(up)):
                rules.append(list(down+up))
    assert len(rules)==fit['candidates']==len(fit['losses'])
    for i,rule in enumerate(rules):
        if i%32==0:
            experiment.guard()
        counts = [[[0,0] for _ in range(4)] for _ in range(2)]
        for half,hist in enumerate(patterns):
            for stream,num in hist.items():
                state = 1
                for y in stream:
                    counts[half][state][y] += num
                    state = rule[state+4*y]
        rates = [(v+1)/(u+v+2) for u,v in counts[0]]
        value = sum(u*p*p+v*(1-p)**2 for (u,v),p in zip(counts[1],rates))
        assert abs(value-fit['losses'][i])<1e-8
        if i==fit['winner']:
            assert fit['rule']==rule and fit['counts']==counts and fit['rates']==rates
    assert fit['winner']==fit['losses'].index(min(fit['losses']))


def advance(mem,received,rule):
    state = mem.copy()
    for j,(a,b) in enumerate(EDGES):
        if a in received and b in received:
            state[j] = rule[mem[j]+(4 if received[a]==received[b] else 0)]
    return state


def select(state,order,fit,method='learn',freq=None,g=None,perm=None):
    def edge(i,j):
        if method=='random':
            return 0
        if method=='given':
            return int(g[i]==g[j])
        if method=='shuffle':
            i,j = perm[i],perm[j]
        pair = tuple(sorted((i,j)))
        if method=='frequency':
            obs = freq[pair]
            return (1+sum(obs))/(2+len(obs))
        return fit['rates'][state[EDGES.index(pair)]]
    ranked = []
    for i,j,k in it.combinations(range(6),3):
        a,b,c = order[i],order[j],order[k]
        score = sum(sorted([edge(a,b),edge(a,c),edge(b,c)]))
        ranked.append((score,i,j,k))
    return [order[j] for j in min(ranked)[1:]]


def replay(s,events,fit,method):
    state = [1]*15
    history = {edge:[] for edge in EDGES}
    expected = s['start'].copy()
    actual = expected.copy()
    values = [0]*10
    assert len(events)==12
    for time,answers in enumerate(s['reports']):
        t = time-4
        grp = s['structure'][time]
        if t<0:
            selected = list(range(6))
        else:
            selected = select(state,s['order'][t],fit,method,history,grp,s['perm'])
        received = {j:answers[j] for j in selected}
        values[8] += len(received)
        if method!='freeze' or t<0:
            state = advance(state,received,fit['rule'])
        for i,j in EDGES:
            if i in received and j in received:
                history[i,j].append(int(received[i]==received[j]))
        if t<0:
            continue
        key,claim = s['proposals'][t]
        assert claim!=actual[key]
        change = int(sorted(received.values())[1])
        if change:
            actual[key] = claim
        assert events[t]==[selected,list(received.values()),change,state,actual]
        if s['signs'][t]:
            expected[key] = claim
        error = change!=s['signs'][t]
        values[0] += error and change==1
        values[1] += error and change==0
        values[2] += error
        duplicates = sum(grp[a]==grp[b] for a,b in it.combinations(selected,2))
        values[3] += duplicates>0
        if t>=6:
            values[4] += error
            values[5] += duplicates>0
        values[7] = sum(a!=b for a,b in zip(expected,actual))
        values[6] += values[7]
        values[9] += 3-duplicates
    assert values[8]==60
    return values


def resume(s,fit,arm,base,trace,reset):
    # Only the individual, pending inquiry and the new response stream enter the restart.
    scene = world(s['seed'])
    row = trace[10]
    p = Person.restore(row['state'],row['sha256'],arm,s['seed'],base)
    loc = [j for j in range(96) if j not in scene['keys']][:16]
    internal = arm in ('core','gate_table','table')
    block = p.directions(loc).tolist() if internal else row['external']
    state,partial = block[:15],block[15]
    assert row['pending']==s['proposals'][6] and row['query']==select(state,s['order'][6],fit)
    assert partial==s['reports'][10][row['query'][0]]
    if reset:
        p.lesson(loc[:15],[1]*15)
        assert p.directions(loc).tolist()==[1]*15+[partial]
    queries_changed = decisions_changed = wrong = miss = 0
    for t in range(6,12):
        if internal:
            state = p.directions(loc[:15]).tolist()
        j,claim = s['proposals'][t]
        query = row['query'] if t==6 else select(state,s['order'][t],fit)
        votes = [partial if t==6 and k==0 else s['reports'][t+4][source] for k,source in enumerate(query)]
        new = advance(state,dict(zip(query,votes)),fit['rule'])
        if internal:
            edits = {loc[k]:new[k] for k in range(15) if state[k]!=new[k]}
            if t==6:
                edits[loc[15]] = 2
            if edits:
                p.lesson(list(edits),list(edits.values()))
        state = new
        accepted = sum(votes)>1
        write = bool(accepted and p.teach_places([scene['keys'][j]],[claim]))
        original = trace[t+5]
        queries_changed += query!=original['query']
        decisions_changed += accepted!=(sum(original['answers'])>1)
        wrong += write and not s['signs'][t]
        miss += bool(s['signs'][t]) and int(p.directions([scene['keys'][j]])[0])!=claim
        if not reset:
            assert query==original['query'] and votes==original['answers']
            assert p.state()==original['state'] and write==original['written']
            assert p.directions(scene['keys']).tolist()==original['places']
    p.lesson(scene['keys'][8:],scene['values'][8:])
    restored = record(p,scene,'continue')
    if not reset:
        assert all(v==trace[-1][k] for k,v in restored.items())
    return [queries_changed,decisions_changed,int(wrong),int(miss)]


def physical(s,fit,tag,base,trace,events):
    arm = tag.split('/')[1]
    scene = world(s['seed'])
    loc = [j for j in range(96) if j not in scene['keys']][:16]
    assert len(trace)==18 and trace[10]['step']=='pending'
    assert len(set(tuple(x[:3]) for x in scene['train']+scene['novel']))==128
    assert len(scene['novel'])==32
    keys = scene['keys']
    truth = [x[3] for x in scene['novel']]
    internal = arm in ('core','gate_table','table')
    wrong = missed = damage = conflict = 0
    initial = trace[2]['places'][4:8]
    for n,row in enumerate(trace):
        p = Person.restore(row['state'],row['sha256'],arm,s['seed'],base)
        replayed = record(p,scene,row['step'])
        assert all(row[k]==v for k,v in replayed.items())
        if n>0:
            assert row['state']['gate']==trace[1]['state']['gate']
        if n>=3 and internal:
            assert row['relation']==p.directions(loc).tolist()
        if n==3:
            state = [1]*15
            for answers in s['reports'][:4]:
                state = advance(state,dict(enumerate(answers)),fit['rule'])
            assert (row['relation']==state+[2] if internal else row['external']==state)
        if n in range(4,17) and n!=10:
            t = n-4-int(n>10)
            key,claim = s['proposals'][t]
            assert row['step']=='message'+str(t) and row['prior']==trace[n-1]['places'][key]
            q,reply,accepted,status,targets = events[t]
            assert row['query']==q and row['answers']==reply
            assert (row['relation']==status+[2] if internal else row['external']==status)
            assert row['written']==bool(accepted and arm!='frozen')
            conflict += row['prior']!=claim
            wrong += int(row['written'] and not s['signs'][t])
            missed += int(s['signs'][t] and row['places'][key]!=claim)
            damage += sum(before==correct and now!=correct for before,now,correct in zip(initial,row['places'][4:8],scene['values'][4:8]))
            if internal:
                assert row['places'][:4]==targets and row['places'][4:8]==initial
        if n>=3 and arm=='core':
            diff = set(np.flatnonzero((p.places!=previous).any(1)))
            allowed = set(loc) if n<17 else set(keys[8:])
            if n in range(4,17) and n!=10:
                assert (keys[key] in diff)==row['written']
                allowed.add(keys[key])
            assert diff<=allowed
        previous = p.places
    restored = resume(s,fit,arm,base,trace,False)
    assert restored[:2]==[0,0]
    reset = resume(s,fit,arm,base,trace,True) if arm=='core' else None
    def novel(r):
        return sum(x==y for x,y in zip(r['rules'][96:],truth))
    return dict(novel=novel(trace[1]),retained=novel(trace[-1]),damage=damage,conflict=conflict,
                address=sum(v==y for v,y in zip(trace[2]['places'][:8],scene['values'][:8])),wrong=wrong,miss=missed,
                continued=sum(v==y for v,y in zip(trace[-1]['places'][8:],scene['values'][8:])),
                bytes=trace[-1]['parameter_bytes'],snapshot=len(encode(trace[10])),resume=restored,reset=reset)


def audit(dest):
    r = json.loads((dest/'report.json').read_bytes())
    seeds = r['seeds']
    assert seeds in ([230999],list(range(231000,231128)))
    fit = r['fit']
    fit_check(fit)
    core = json.loads((dest/'core.json').read_bytes())
    base = Backbone(public_seed(seeds[0]))
    rows,first,proof = {},{},{}
    with gzip.open(dest/'events.jsonl.gz','rt') as file:
        for arm in ARMS:
            for seed in seeds:
                s,results = json.loads(next(file))
                assert s==experiment.scene(seed,arm) and set(results)==set(METHODS)
                assert sum(s['signs'])==6 and len(set(tuple(x) for x in s['proposals']))==12
                if arm=='stable':
                    first[seed] = results
                for method,(events,z) in results.items():
                    if arm=='switch':
                        assert events[:6]==first[seed][method][0][:6]
                    assert replay(s,events,fit,method)==z
                    rows.setdefault(arm+'/'+method,[]).append(z)
                if seed==seeds[0] and arm in ARMS[:2]:
                    for mode in (('core','gate_table','table','online','frozen') if arm=='stable' else ('core','gate_table')):
                        tag = arm+'/'+mode
                        proof[tag] = physical(s,fit,tag,base if mode in ('core','frozen') else None,core[tag],results['learn'][0])
        assert not file.read()
    assert set(proof)==set(core)
    assert core['stable/core'][:10]==core['switch/core'][:10]
    assert core['stable/core'][10]['query']==core['switch/core'][10]['query']
    totals = {k:list(map(sum,zip(*v))) for k,v in rows.items()}
    assert totals==r['totals'] and r['primary']=={k:v[2] for k,v in totals.items()}
    draws = np.random.default_rng(1177).integers(len(seeds),size=(5000,len(seeds)))
    tests = {}
    for k,v in rows.items():
        arm,m = k.split('/')
        if m=='learn':
            continue
        for j,suffix in [(2,'/all'),(4,'/after')]:
            d = np.array([x[j]-y[j] for x,y in zip(rows[arm+'/learn'],v)])
            tests[k+suffix] = dict(diff=int(sum(d)),wins=int((d<0).sum()),ties=int((d==0).sum()),
                                   ci=np.percentile(d[draws].mean(1),[2.5,97.5]).tolist())
    assert tests==r['tests']
    gates = {k:tests[k]['ci'][1]<0 for k in ('stable/random/all','stable/shuffle/all','stable/frequency/all','switch/freeze/after','switch/random/after')}
    a,b = totals['stable/learn'],totals['stable/random']
    gates.update(wrong=a[0]<=b[0],miss=a[1]<=b[1],duplicate=a[3]<b[3])
    assert gates==r['gates'] and r['passed']==(all(gates.values()) if len(seeds)>1 else None)
    core_pass = all(z['novel']==z['retained']==32 and z['continued']==2 and z['damage']==0 and z['address']==8 for k,z in proof.items() if k.endswith('/core'))
    output = dict(physical=proof,core_pass=core_pass,overall=bool(core_pass and r['passed']) if len(seeds)>1 else None)
    path = dest/'intervention.json'
    if path.exists():
        assert json.loads(path.read_bytes())==output
    else:
        path.write_bytes(encode(output)+b'\n')
    print('verified',len(seeds)*24,'trajectories and seven restarts',output['overall'],proof['stable/core'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
