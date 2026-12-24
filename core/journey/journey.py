"""Shared synthetic curriculum and evidence. No exam label is sent to Person."""
from time import perf_counter_ns, process_time_ns
import os
import numpy as np
from person import Person, Backbone, ARMS, digest, encode, public_seed


def world(seed, correlated=False):
    rng = np.random.default_rng(42000+seed)
    g, a = rng.permutation(8), rng.permutation(8)
    groups = [[], []]
    for i in range(8):
        for j in range(8):
            for state in (0, 1):
                y = int(a[j] < 4) if g[i] < 4 else state
                groups[int((g[i]+a[j])%4 == 0)].append([i, j, state, y])
    keys = rng.choice(96, 10, replace=False).tolist()
    values = rng.integers(4, size=10).tolist()
    old = values[0]
    false, new = (old+2)%4, (old+1)%4
    return dict(train=groups[0], novel=groups[1], keys=keys, values=values,
                notices=[[false, [false, false if correlated else old, old]],
                         [new, [old, old if correlated else new, new]]])


def record(person, scene, name):
    questions = [r[:3] for r in scene['train']+scene['novel']]
    rules = person.transitions(questions).tolist()
    loc = person.directions(scene['keys']).tolist()
    state = person.state()
    return dict(step=name, rules=rules, places=loc, state=state, sha256=digest(state),
                bytes=len(encode(state)), parameter_bytes=person.places.nbytes+person.gate.nbytes)


def segment(seed, saved=None, factory=public_seed, correlated=False, tick=lambda: None):
    scene = world(seed, correlated)
    rows = {}
    if saved is not None:
        assert saved['world'] == digest(scene) and saved['pid'] != os.getpid()
    for arm in ARMS:
        tick()
        wall, cpu = perf_counter_ns(), process_time_ns()
        b = Backbone(factory(seed)) if arm in ('core', 'frozen') else None
        setup = perf_counter_ns()-wall
        trace = []
        def mark(name):
            tick()
            trace.append(record(person, scene, name))
        if saved is None:
            person = Person(arm, seed, b)
            mark('birth')
            person.teach_rules([r[:3] for r in scene['train']], [r[3] for r in scene['train']])
            mark('rules')
            person.lesson(scene['keys'][:8], scene['values'][:8])
            mark('skill2')
            for name, (claim, replies) in zip(('false', 'correction'), scene['notices']):
                def ask(key, source):
                    assert key == scene['keys'][0] and 0 <= source < 3
                    return replies[source]
                person.notice(scene['keys'][0], claim, ask)
                mark(name)
        else:
            data = saved['snapshots'][arm]
            person = Person.restore(data['state'], data['sha256'], arm, seed, b)
            mark('restore')
            person.lesson(scene['keys'][8:], scene['values'][8:])
            mark('continue')
        rows[arm] = dict(trace=trace, wall_ns=perf_counter_ns()-wall, cpu_ns=process_time_ns()-cpu,
                         setup_ns=setup, shared_bytes=b.size+b.index_size if b else 0)
    return dict(seed=seed, pid=os.getpid(), world=digest(scene), rows=rows)


def snapshot(first):
    snaps = {}
    for k, row in first['rows'].items():
        last = row['trace'][-1]
        snaps[k] = {s:last[s] for s in ('state', 'sha256')}
    return dict(world=first['world'], pid=first['pid'], snapshots=snaps)


def score(first, second, correlated=False):
    scene = world(first['seed'], correlated)
    assert first['world'] == second['world'] == digest(scene)
    assert first['pid'] != second['pid'] and first['seed'] == second['seed']
    assert len(scene['train']) == 96 and len(scene['novel']) == 32
    assert len({tuple(r[:3]) for r in scene['train']+scene['novel']}) == 128
    assert sum(r[2] != r[3] for r in scene["novel"]) == 8
    truth = np.array([r[3] for r in scene['train']+scene['novel']])
    target = np.array(scene['values'])
    false, new = [pair[0] for pair in scene['notices']]
    out = {}
    for arm in ARMS:
        a, b = first['rows'][arm], second['rows'][arm]
        t = a['trace']+b['trace']
        assert [e['step'] for e in t] == ['birth','rules','skill2','false','correction','restore','continue']
        for i, e in enumerate(t):
            state = e['state']
            assert e['sha256'] == digest(state) and state['arm'] == arm and state['seed'] == first['seed']
            assert state['backbone'] == t[0]['state']['backbone']
            if i:
                prev = t[i-1]['state']['events']
                assert state['events'][:len(prev)] == prev and len(state['events']) == len(prev)+(i!=5)
        rules = np.asarray([e['rules'] for e in t]) == truth
        d = np.asarray([e['places'] for e in t])
        events = t[4]['state']['events'][2:]
        for event, (claim, replies), old in zip(events, scene['notices'], d[2:4, 0]):
            answers = event['replies']
            assert event['claim'] == claim and answers == replies[:len(answers)]
            assert event['conflict'] == (event['prior'] != claim) and event['prior'] == old
            assert len(answers) == (0 if old == claim else 2 if replies[0] == replies[1] else 3)
        changed = np.flatnonzero(np.any(np.asarray(t[4]['state']['places']) !=
            np.asarray(t[3]['state']['places']),axis=-1) if arm in ('core','frozen','online') else
            np.asarray(t[4]['state']['places']) != np.asarray(t[3]['state']['places'])).tolist()
        if arm == 'core':
            assert changed in ([], [scene['keys'][0]])
            assert all(e['state']['gate'] == t[1]['state']['gate'] for e in t[1:])
        restart = all(t[4][k] == t[5][k] for k in ('rules','places','sha256','state'))
        stable = (d[2,1:8] == target[1:8])
        out[arm] = dict(initial=int(rules[0,96:].sum()), train=int(rules[1,:96].sum()),
            novel=int(rules[1,96:].sum()), novel_final=int(rules[-1,96:].sum()),
            rule_loss=int((rules[1]&~rules[2]).sum()), rule_loss_end=int((rules[1]&~rules[-1]).sum()),
            skill2=int((d[2,:8]==target[:8]).sum()), stable_before=int(stable.sum()),
            lost=int((stable & (d[4,1:8]!=target[1:8])).sum()),
            lost_end=int((stable & (d[-1,1:8]!=target[1:8])).sum()),
            false_write=int(events[0]['written']), false_answer=int(d[3,0]==false),
            false_drift=int(d[3,0]!=d[2,0]), checks=[len(e['replies']) for e in events],
            conflicts=[int(e['conflict']) for e in events], changed_rows=changed,
            missed=int(d[4,0]!=new), missed_end=int(d[-1,0]!=new), restart=restart,
            continued=int((d[-1,8:]==target[8:]).sum()), continued_before=int((d[5,8:]==target[8:]).sum()),
            wall_ms=(a['wall_ns']+b['wall_ns'])/1e6,cpu_ms=(a['cpu_ns']+b['cpu_ns'])/1e6,
            setup_ms=(a['setup_ns']+b['setup_ns'])/1e6,personal_bytes=t[4]['parameter_bytes'],
            snapshot_bytes=t[4]['bytes'],shared_bytes=a['shared_bytes'])
    return out


def passed(row):
    c = row['core']
    return (c['novel'] >= 29 and c['train'] >= 87 and c['skill2'] == 8 and c['checks'] == [3,3]
            and len(c['changed_rows']) == 1 and c['restart'] and c['continued'] == 2
            and not any(c[k] for k in ('rule_loss','rule_loss_end','lost','lost_end','false_write',
                                       'false_answer','false_drift','missed','missed_end')))
