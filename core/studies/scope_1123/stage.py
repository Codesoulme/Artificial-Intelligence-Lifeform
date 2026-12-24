import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
U='local_1122b'

def prepare():
    h=previous(U,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in ('task.py','access.py','state1121.py','local1122.py'))
    assert previous(U,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']

def train(i):return previous(U,f'fit{i}',f'fit{i}.npz')
def features():return previous(U,'prepare','queries.npz')['x']
def trials():return previous(U,'prepare','train.npz')['trial']

def fit(i):
    from scope1123 import plan
    locked();return save(f'fit{i}',**plan(train(i),features(),trials()))

def cold(i):
    import numpy as np
    from scope1123 import plan
    locked();assert require(f'fit{i}')['pid']!=os.getpid();a=load(f'fit{i}');ref=plan(train(i),features(),trials());prev=previous(U,f'read{i}',f'read{i}.npz')
    for k in a:np.testing.assert_array_equal(a[k],ref[k])
    np.testing.assert_array_equal(a['base'],prev['second'][0]>.5);np.testing.assert_array_equal(a['full'],prev['third'][:,0]>.5)
    return save(f'read{i}',**ref)

def report(i,verify=False):
    from scope1123 import score
    for k in (f'fit{i}',f'read{i}'):require(k)
    a=load(f'read{i}');r=score(a,previous(U,'prepare','exam.npz'),tick)
    if verify:
        from math import comb
        for n in (1,3,5):
            independent=sum(comb(n,k)*.85**k*.15**(n-k) for k in range(n//2+1,n+1))
            assert abs(r['results']['independent'+str(n)]['active']['scope']-independent)<1.e-10
            assert abs(r['results']['shared'+str(n)]['active']['scope']-.85)<1.e-10
    return r

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(row['passed'] for row in rows),transfer=all(row['transfer'] for row in rows),same=rows[0]==rows[1]==rows[2],results=rows[0]['results']['independent5']));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
