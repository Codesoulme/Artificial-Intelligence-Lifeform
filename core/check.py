from pathlib import Path
import hashlib, json, re, zipfile
root = Path(__file__).resolve().parent
files = json.loads((root/'manifest.json').read_bytes())
for name, expected in files.items():
    path = root/name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    if path.suffix == '.md':
        for link in re.findall(r'\]\(([^)]+)\)', path.read_text('utf8')):
            assert (path.parent/link).exists(), (name, link)
    if path.suffix == '.py':
        compile(path.read_bytes(), name, 'exec')
reports = list(root.glob('studies/*/evidence/report.json'))
assert len(reports) == 26
for report in reports:
    json.loads(report.read_bytes())
    json.loads(report.with_name('audit.json').read_bytes())
folder = root/'studies/allocate_1127/evidence'
scores = json.loads((folder/'audit.json').read_bytes())['scores']
rows = json.loads((folder/'report.json').read_bytes())
assert len(rows) == len(scores) == 3
for row, recorded in zip(rows, scores):
    assert len(row['results']) == 8
    for group, r in row['results'].items():
        assert r['compact']['correct'] == recorded[group]
        if group != 'random':
            assert r['compact']['correct'] >= .9*r['total']
            assert not any((r['flips'],r['unmarked'],r['invalid'],r['compact']['forgot']))
with zipfile.ZipFile(root/'studies/portable_1102/evidence/spora_control_1102.zip') as z:
    assert z.testzip() is None and len(z.namelist()) == 6
print('Verified',len(files),'files and',len(reports),'report pairs')

# Inspect the saved individuals without needing NumPy or the original laboratory.
def signature(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()

journey = root/'journey'
all_scores = json.loads((journey/'report.json').read_bytes())
assert len(all_scores)==3
for sub, condition in [('sample','portable'), ('failure','portable_bad'),
                       ('trained','trained'), ('trained_failure','trained_bad')]:
    folder = journey/sub
    before, after, saved, world = [json.loads((folder/(k+'.json')).read_bytes())
                                   for k in ('before','after','snapshot','world')]
    assert before['world']==after['world']==saved['world']==signature(world)
    assert before['pid']==saved['pid']!=after['pid']
    assert len(before['rows'])==5
    for arm in before['rows']:
        trace = before['rows'][arm]['trace']+after['rows'][arm]['trace']
        assert len(trace)==7 and trace[4]['state']==saved['snapshots'][arm]['state']
        assert trace[4]['sha256']==saved['snapshots'][arm]['sha256']
        assert all(t['sha256']==signature(t['state']) for t in trace)
        assert all(trace[4][k]==trace[5][k] for k in ('sha256','rules','places'))
        metrics = all_scores[0][condition][arm]
        assert sum(x==y[3] for x,y in zip(trace[1]['rules'][96:],world['novel']))==metrics['novel']
        assert int(trace[3]['state']['events'][-1]['written'])==metrics['false_write']
        assert int(trace[4]['places'][0]!=world['notices'][1][0])==metrics['missed']
    for run in all_scores:
        c = run[condition]['core']
        assert c['restart'] and c['novel']==32 and c['continued']==2
        assert c['false_write']==c['missed']==int(condition.endswith('_bad'))
print('Verified 20 seven-stage records, snapshots, restart and both failure conditions')

feedback = root/'feedback'
for name in ('report.json','mixed_report.json'):
    rows=json.loads((feedback/name).read_bytes())
    assert len(rows)==3
    assert all(set(row['groups'])=={'full','sparse'} for row in rows)
    assert all(len(g)==5 for row in rows for g in row['groups'].values())
    assert not any(row['passed'] for row in rows)
lag=[row['groups']['full']['on_change']['arms']['mixed'] for row in rows]
assert sum(x['affected'] for x in lag)==3022 and sum(x['lag_right'] for x in lag)==214
print('Verified feedback report coverage. Re-run feedback/reproduce*.py for numerical checks.')

def data(name):
    return json.loads((feedback/name).read_bytes())
for study,count in [(1137,2),(1138,3),(1139,5)]:
    records=data(f'report_{study}.json')
    assert len(records)==3 and all(set(r['groups'])=={'full','sparse'} for r in records)
    assert all(len(c)==count and not any(g['passed'] for g in c.values()) for r in records for c in r['groups'].values())
for i,rec in enumerate(data('report_1140.json')):
    initial=data(f'origin{i}.json')
    assert rec['origin']==initial['sha256']==signature(initial['state'])
    assert not rec['passed'] and not rec['refused'] and rec['extra']==161
    if i==0:assert initial==json.loads((journey/'failure/after.json').read_bytes())['rows']['core']['trace'][-1]
for key,stage in [('mid','half'),('final','end')]:
    obj=data('example_'+stage+'.json')
    assert signature(obj['snapshot'])==obj['sha256']==data('report_1140.json')[0][key]
    assert obj['snapshot']['weights']==signature(data('time_weights0.json'))
first=data('example_before.json');last=data('example_after.json')
assert first['rules']==last['rules']==data('origin0.json')['rules']
assert first['trace'][-1]['places']==last['initial']
steps=first['trace']+last['trace'];assert [s['t'] for s in steps]==list(range(96))
assert all(sum(e['refresh'] for e in steps[j:j+4])==1 for j in range(0,96,4))
assert data('audit_1140.json')['engineering'] and data('audit_1141.json')['passed']
print('Verified 60 timing comparisons, three origins, checkpoint, final state and 96-step example.')

limits=data('report_1143.json')
assert len(limits)==5 and all(r['incompatible'] for r in limits.values())
for case,r in data('report_1142.json').items():
    assert r['none']<=limits[case]['current']<=r['budget']<=r['all']
    assert limits[case]['miss_bound']>=r['miss_bound']
assert data('audit_1144.json')['passed'] and len(data('report_1144.json'))==3
print('Verified five oracle comparisons and three CLI jobs. Run feedback/reproduce_bounds.py for exact arithmetic.')

revision = data('audit_1150.json')
assert revision['passed'] and revision['conditions']==132
num=0
for number in range(1145,1150):
    rows=data(f'report_{number}.json')
    assert len(rows)==3 and all(not r['passed'] for r in rows)
    for row in rows:
        for group in row['groups'].values():
            for case in (group['conditions'] if number==1149 else group).values():
                num+=1
                for q in case['arms'].values():
                    assert q['waiting']+q['damage_time']+q['initial_time']==q['errors']==round((1-q['mean'])*46080)
assert num==132
rows=data('report_1149.json')
cases=[c for row in rows for g in row['groups'].values() for c in g['conditions'].values()]
assert len(cases)==12 and sum(c['passed'] for c in cases)==3 and not any(c['absolute'] for c in cases)
for g,advantage in [('full',38),('sparse',23)]:
    selected=[c for row in rows for c in row['groups'][g]['conditions'].values()]
    totals={a:sum(round(c['arms'][a]['first']*768) for c in selected) for a in ('same','zero','opposite')}
    assert totals==revision['early'][g] and totals['same']-totals['zero']==advantage
print('Verified 132 revision comparisons, error durations and early transfer counts.')

trust=data('report_1151.json')
assert len(trust)==3 and not data('audit_1151.json')['passed']
for g,expected in [('full',-8),('sparse',-19)]:
    def early(arm):
        return sum(c['early'] for r in trust for c in r['groups'][g]['arms'][arm]['parts'].values())
    assert early('adaptive')-early('reset')==expected
    assert all(not r['groups'][g]['passed'] and not any(r['groups'][g]['absolute']) for r in trust)
portable=data('report_1152.json')
jobs=data('report_1153.json')
assert len(portable)==3 and len(jobs)==6 and data('audit_1153.json')['passed']
assert {(x['index'],x['branch']) for x in jobs}=={(i,b) for i in range(3) for b in ('change','steady')}
for job in jobs:
    i=job['index'];case=portable[i][job['branch']]
    assert case['initial']==data('report_1140.json')[i]['final']
    assert not case['passed'] and not case['mismatch'] and case['table']==case['adaptive']
    assert job['errors']==96-case['adaptive']['current']
for branch,values in [('steady',[112,113,113]),('change',[111,110,111])]:
    group=[q[branch] for q in portable]
    assert [sum(x['adaptive']['post'] for x in group)]+[sum(x['controls'][k]['metrics']['post'] for x in group) for k in ('inherit','reset')]==values
before,after=[data('transfer_'+k+'.json') for k in ('before','after')]
for part,name,t in ((before,'mid',50),(after,'final',96)):
    snapshot=part['snapshot']
    assert signature(snapshot)==part['sha256']==portable[0]['change'][name]
    assert snapshot['weights']==signature(data('context_weights0.json')['context'])
    assert snapshot['t']==t and [h['t'] for h in snapshot['pending']]==list(range(t-3,t))
assert before['rules']==after['rules']==data('origin0.json')['rules']
assert before['initial']==data('example_after.json')['trace'][-1]['places']
assert before['trace'][-1]['places']==after['initial']
trace=before['trace']+after['trace']
assert [x['t'] for x in trace]==list(range(96))
errors=data('transfer_errors.json')
assert len({q['t'] for q in errors})==len(errors)==96-portable[0]['change']['adaptive']['current']
for q in errors:
    row=trace[q['t']]
    assert row['places'][q['key']]==q['observed']!=q['expected'] and row['key']==q['key']
print('Verified transfer comparisons, six restarts and the published example with all its errors.')

# Count each paired test world once per branch. Do not treat branches as independent people.
summary=data('audit_1157.json')
assert summary['passed'] and len(data('report_1157.json'))==18
cases=arms=0
split={}
for n in (1154,1155,1156):
    rows=data(f'report_{n}.json');audit=data(f'audit_{n}.json')
    assert len(rows)==3 and not audit['passed'] and audit['absolute']==0
    assert sum(g['passed'] for row in rows for g in row['groups'].values())==audit['joint']
    for i,row in enumerate(rows):
        personal=data(f'personal_{n}_{i}.json')
        assert set(row['groups'])==set(personal)=={'full','sparse'}
        for key,group in row['groups'].items():
            assert not any(group['absolute'])
            shapes={'pooled':(48,2,4)}
            if n!=1156:shapes['cue']=(48,2,4)
            if n!=1154:shapes.update(deltas=(48,2,2),rates=(48,2,2))
            if n==1155:shapes['selector']=(48,)
            if n==1156:shapes['taught']=(2,48,2,2)
            def check_shape(x,shape):
                if not shape:return isinstance(x,(int,float))
                return isinstance(x,list) and len(x)==shape[0] and all(check_shape(v,shape[1:]) for v in x)
            assert set(shapes)==set(personal[key])
            for field,shape in shapes.items():assert check_shape(personal[key][field],shape),(n,i,key,field)
            world=group['cases']
            if n==1156:
                part=split.setdefault(key,dict(all=0,out=0,back=0,other=0))
                for a,b in zip(world['steady'],world['switch']):
                    assert all(a[k]['early']==b[k]['early'] for k in a)
                    for label,k in [('all','correct'),('out','out'),('back','back')]:
                        part[label]+=b['track'][k]-b['reset'][k]
                part['other']=part['all']-part['out']-part['back']
                world=world['steady']+world['switch']
            assert len(world)==(8 if n==1156 else 4)
            for trial in world:
                cases+=1;arms+=len(trial)
                assert len({(v['refresh'],v['visible'],v['calls']) for v in trial.values()})==1
                for v in trial.values():
                    assert v['errors']==v['waiting']+v['damage_time']+v['initial_time']
                    assert round(v['current']*4608)==v['correct']
assert cases==summary['cases']==96 and arms==summary['arms']==672
assert split==summary['split']==dict(full=dict(all=74,out=-58,back=-79,other=211),sparse=dict(all=-71,out=-36,back=-24,other=-11))
print('Verified personal weight coverage, 672 comparisons and both post-change windows.')
