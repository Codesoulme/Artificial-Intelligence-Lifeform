import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
U='feedback_1119'

def prepare():
    h=previous(U,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in h if k.endswith('.py') and k not in ('guard.py','stage.py'))
    assert not previous(U,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']

def fit(i):
    from polarity1120 import learn
    locked();return save(f'fit{i}',**learn(i))

def decomposition(i):
    from polarity1120 import influence
    return influence(i,previous(U,f'fit{i}',f'fit{i}.npz'),previous(U,f'read{i}',f'read{i}.npz'),tick)

def cold(i):
    from polarity1120 import evaluate
    locked();assert require(f'fit{i}')['pid']!=os.getpid();u,v=decomposition(i)
    name=f'impact{i}.json';emit(name,v)
    return save(f'read{i}',**evaluate(load(f'fit{i}')))+save(f'measure{i}',**u)+[name]

def report(i,verify=False):
    import numpy as np
    from polarity1120 import learn,evaluate,summarize
    for k in (f'fit{i}',f'read{i}'):require(k)
    m=load(f'fit{i}');d=load(f'read{i}');u=load(f'measure{i}');v=data(f'impact{i}.json')
    if verify:
        ref,details=decomposition(i);assert details==v
        for truth,out in ((learn(i),m),(evaluate(m),d),(ref,u)):
            for k,a in truth.items():np.testing.assert_array_equal(a,out[k])
    return summarize(d,u,v)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(row['passed'] for row in rows),scores=[dict(totals=r['totals'],loss=r['net_loss'],error=r['trace']['error']) for r in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
