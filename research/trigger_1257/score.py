"""T1257. Compare actual continuous paths and the proposal before each constraint."""
from pathlib import Path
from collections import Counter
import gzip
import json
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from cross_1255.score import read, digest, measure, evaluate, ARMS

POLICIES = ('plain','always','when')


def archive(folder,name):
    root = HERE.parent/folder/'results'
    assert digest(root/name) == read(root/'records.json')[name]
    return read(root/name)


def choices(scores,order):
    assert sorted(order) == list(range(6)) and len(scores) == 6
    result = [None]*6
    for slot,(x,y) in zip(order,scores,strict=True):
        assert len(x) == len(y) == 4
        result[slot] = max(range(4),key=lambda i:x[i]+y[i])
    return result


def sources(tag,seed,cue,features):
    name = f'{seed}-c{cue}-'
    plain = {'aa':'successive_1250','bb':'shift_1254'}.get(tag,'cross_1255')
    mode = tag if plain == 'cross_1255' else 'clear'
    base = archive(plain,name+mode+'.json.gz')
    if tag == 'aa':
        always = archive('shield_1253',name+'clear.json.gz')
    elif tag == 'bb':
        always = archive('shift_1254',name+'shield.json.gz')
    else:
        always = read(features/(name+tag+'-always.json.gz'))
        assert always['mode'] == tag+'-always'
    live = seed == 283000 and tag[1] == 'a'
    when = read(features/(name+tag+'-when.json.gz')) if live else base
    if live:
        assert when['mode'] == tag+'-when'
    for doc in (base,always,when):
        assert doc['seed'] == seed and doc['first'] == cue and len(doc['rows']) == 24
        assert doc['personalBytes'] == 131072
        for k in ('identity','projection','extra','questions'):
            assert base[k] == doc[k]
    assert always['historyBytes'] == 36 and (not live or when['historyBytes'] == 36)
    return base,always,when,live


def replay(features=HERE/'results'):
    reference = archive('cross_1255','decisions.json.gz')
    warning = archive('warning_1256','decisions.json.gz')
    rows = {}
    for tag in ARMS:
        for seed in (282000,283000):
            for cue in (34,35):
                base,always,when,live = sources(tag,seed,cue,features)
                for n,examples in enumerate(zip(base['rows'],always['rows'],when['rows'],strict=True)):
                    assert len({r['initial'] for r in examples}) == 1
                    assert all(len(r['steps']) == 9 for r in examples)
                    order = [e['item'] for e in examples[0]['steps'][:6]]
                    previous = None
                    diverged = False
                    for step,triple in enumerate(zip(*(r['steps'] for r in examples),strict=True),1):
                        plain,all_step,cond = triple
                        key = f'{tag}-{seed}-{cue}-{n:02}-{step}'
                        original = reference[tag[0]+key[2:]]
                        slot,y = plain['item'],plain['receipt']
                        assert original['slot'] == slot and original['labels'][slot] == y
                        row = {k:original[k] for k in ('slot','labels','table','priorChanges')}
                        row.update(arms={},live=live,trigger=[],proposal=None)
                        for policy,event in zip(POLICIES,triple,strict=True):
                            assert (event['item'],event['receipt']) == (slot,y)
                            if step <= 7 or (policy=='when' and not diverged):
                                assert all(event[k]==plain[k] for k in ('pre','native','projection','prepared'))
                            view = event['read'] or plain['read']
                            assert event.get('end',view['state']) == view['state']
                            if step<=6:
                                assert view == plain['read'] and event.get('protection') is None
                            row['arms'][policy] = measure(view,slot,y,True)
                        assert row['arms']['plain'] == original['arms'][tag]
                        if step>=7:
                            normal = warning[key]
                            before = previous['arms']['when']['protected'][:6]
                            actual = row['arms']['when']['protected'][:6]
                            assert normal['after'] == row['arms']['plain']['protected'][:6]
                            if live:
                                detail = cond['diagnostic']
                                assert choices(detail['before'],order) == before
                                proposal = choices(detail['candidate'],order)
                                if not diverged:
                                    assert detail['trial'] == plain['read']['state']
                                    assert proposal == normal['after']
                                if not cond['protection']:
                                    assert detail['trial'] == cond['end'] and proposal == actual
                            else:
                                assert not normal['alarms']['changed']
                                proposal = choices(plain['read']['score'][2:8],list(range(6)))
                                assert proposal == actual
                            trigger = [i for i in range(6) if i!=slot and proposal[i]!=before[i]]
                            if not diverged:
                                assert trigger == normal['alarms']['changed']
                            assert bool(cond.get('protection')) == bool(trigger)
                            for event in (all_step,cond) if trigger else (all_step,):
                                stats = event['protection']
                                assert set(stats)=={'m2.','m4.'}
                                assert all(s['rank']==6 and max(s['stay'],s['spill'])<=1e-6
                                           for s in stats.values())
                            row.update(trigger=trigger,proposal=proposal)
                            diverged |= bool(trigger)
                        rows[key] = previous = row
    assert len(rows) == 3456
    return rows


FIELDS = ('last previous prior old route earlyErr conflictErr complete completeErr held '
          'forgot retain gained lost perfect damage restored activated candidateRecovery '
          'blocked newError rescued candidateDamage prevented calls').split()


def score(rows):
    cells = {}
    recoveries = {}
    effects = {}
    damage = {}
    for tag in ARMS:
        cells[tag] = {}
        for policy in POLICIES:
            ticks = Counter(dict.fromkeys(FIELDS,0))
            failures = set()
            events = []
            for key,row in rows.items():
                if not key.startswith(tag+'-'):
                    continue
                v,errors = evaluate(row,policy)
                plain = evaluate(row,'plain')[1]
                if errors:
                    failures.add(key[:-2])
                ticks.update({k:z for k,z in v.items() if k in FIELDS})
                ticks.update(gained=len(plain-errors),lost=len(errors-plain))
                step = int(key[-1])
                if step < 7:
                    continue
                ticks['calls'] += int(policy=='always' or policy=='when' and bool(row['trigger']))
                prev = rows[key[:-1]+str(step-1)]
                before = prev['arms'][policy]['protected']
                after = row['arms'][policy]['protected']
                for i,y in enumerate(row['labels']):
                    event = f'{key}/{i}'
                    if i != row['slot']:
                        if before[i]==y!=after[i]:
                            ticks['damage'] += 1
                            events.append(event)
                        if before[i]!=y==after[i]:
                            ticks['restored'] += 1
                            if policy=='plain':
                                recoveries[event] = {m:[prev['arms'][m]['protected'][i],row['arms'][m]['protected'][i],y]
                                                     for m in POLICIES}
                    if policy!='when':
                        continue
                    trial = row['proposal'][i]
                    recovery = i!=row['slot'] and before[i]!=y==trial
                    harm = i!=row['slot'] and before[i]==y!=trial
                    ticks.update(activated=int(i in row['trigger']),candidateRecovery=int(recovery),
                                 candidateDamage=int(harm),blocked=int(recovery and after[i]!=y),
                                 prevented=int(harm and after[i]==y),newError=int(trial==y!=after[i]),
                                 rescued=int(trial!=y==after[i]))
                    if trial!=after[i] or i in row['trigger']:
                        effects[event] = dict(prior=before[i],candidate=trial,final=after[i],gold=y,slot=row['slot'])
            assert ticks['prior']==2880 and ticks['retain']==288
            ticks['perfect'] = 96-len(failures)
            cells[tag][policy] = dict(ticks)
            damage[tag+'-'+policy] = sorted(events)
    assert len(recoveries)==6
    assert [cells[t]['plain']['damage'] for t in ARMS]==[11,0,11,0]
    passes = (all(cells[t]['when']['damage']<cells[t]['plain']['damage'] for t in ('aa','ba'))
              and all(not c['when']['lost'] and not c['when']['blocked']
                      and c['when']['perfect']>=c['always']['perfect'] for c in cells.values())
              and sum(c['when']['calls'] for c in cells.values())<1152)
    return dict(cells=cells,passes=passes,damage=damage,recoveries=recoveries,effects=effects)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    start = time.perf_counter_ns()
    rows = replay(Path(sys.argv[2]) if len(sys.argv)>2 else HERE/'results')
    doc = score(rows)
    timing = dict(count=len(rows),ns=time.perf_counter_ns()-start)
    if len(sys.argv)==1:
        dst = HERE/'results'
        assert read(dst/'score.json') == doc and read(dst/'decisions.json.gz') == rows
        assert all(digest(dst/k)==v for k,v in read(dst/'records.json').items())
    else:
        dst = Path(sys.argv[1])
        dst.mkdir(exist_ok=True)
        for k,v in [('score.json',doc),('decisions.json.gz',rows),('timing.json',timing)]:
            raw = (json.dumps(v,sort_keys=True,indent=2)+'\n').encode()
            with (dst/k).open('xb') as f:
                f.write(gzip.compress(raw,mtime=0) if k.endswith('.gz') else raw)
    print('Verified',len(rows),'matched steps. Passed:',doc['passes'])
