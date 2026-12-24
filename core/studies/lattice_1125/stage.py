import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
U='extent_1124'

def prepare():
    h=previous(U,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in ('task.py','access.py'))
    assert not previous(U,'audit','audit.json')['transfer']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']

def inputs():return previous(U,'prepare','inputs.npz')
def targets():return previous(U,'prepare','world.npz')['scopes']

def fit(i):
    from lattice1125 import simulate
    locked();return save(f'fit{i}',**simulate(inputs(),targets(),i,tick))

def cold(i):
    from lattice1125 import audit_all
    locked();assert require(f'fit{i}')['pid']!=os.getpid();return save(f'read{i}',rows=audit_all(inputs(),i,tick))

def report(i,verify=False):
    import numpy as np
    from lattice1125 import simulate,stats,audit_all,functions,properties
    for k in (f'fit{i}',f'read{i}'):require(k)
    m=load(f'fit{i}');a=load(f'read{i}')['rows'];d=inputs();y=targets()
    if verify:
        for k,v in simulate(d,y,i,tick).items():np.testing.assert_array_equal(v,m[k])
        np.testing.assert_array_equal(a,audit_all(d,i,tick))
        for j,c in enumerate(properties(d)):
            b=functions()[:,c];assert all(np.any(np.all(b==u,axis=1)) for u in y[:7,j])
    return stats(d,y,m,a)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(r['passed'] for r in rows),complete=all(r['complete'] for r in rows),scores=[{k:r[k] for k in ('depths','max_depth','max_asked','total','within3')} for r in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
