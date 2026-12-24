import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
U='binding_1118'

def prepare():
    h=previous(U,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in h if k.endswith('.py') and k not in ('guard.py','stage.py'))
    assert not previous(U,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']

def fit(i):
    from feedback1119 import runtrain
    locked();return save(f'fit{i}',**runtrain(i,tick))

def cold(i):
    from feedback1119 import enumerate_all
    locked();assert require(f'fit{i}')['pid']!=os.getpid()
    return save(f'read{i}',**enumerate_all(i,tick))

def report(i,verify=False):
    import numpy as np
    from feedback1119 import runtrain,enumerate_all,summarize
    for k in (f'fit{i}',f'read{i}'):require(k)
    m=load(f'fit{i}');d=load(f'read{i}')
    if verify:
        for ref,out in ((runtrain(i,tick),m),(enumerate_all(i,tick),d)):
            for k,v in ref.items():np.testing.assert_array_equal(v,out[k])
    return summarize(i,m,d)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(row['passed'] for row in rows),scores=[dict(eligible=row['eligible'],active=row['curves']['active']['scores'][4],error=row['error']) for row in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
