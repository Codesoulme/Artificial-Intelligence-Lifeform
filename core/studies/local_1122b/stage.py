import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
U='state_1121'

def prepare():
    from local1122 import generate
    h=previous(U,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in ('task.py','access.py','state1121.py'))
    assert not previous(U,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')})
    d,t=generate();return ['lock.json']+save('train',**t)+save('queries',x=d.pop('x'))+save('exam',**d)

def initial(i):return previous(U,f'fit{i}',f'fit{i}.npz')['gate'][0]

def fit(i):
    from local1122 import runfit
    locked();return save(f'fit{i}',**runfit(initial(i),load('train'),tick))

def cold(i):
    from local1122 import predict,oracle
    locked();assert require(f'fit{i}')['pid']!=os.getpid();m=load(f'fit{i}')
    upper=oracle(m['after'][-1],load('train'),load('exam')['where'],tick)
    return save(f'read{i}',**predict(load('queries')['x'],m,upper))

def report(i,verify=False):
    import numpy as np
    from local1122 import generate,runfit,stats
    for k in (f'fit{i}',f'read{i}'):require(k)
    m=load(f'fit{i}');z=load(f'read{i}');d=dict(**load('queries'),**load('exam'))
    if verify:
        a=previous('local_1122',f'fit{i}',f'fit{i}.npz');b=previous('local_1122',f'read{i}',f'read{i}.npz')
        for k in a:
            if k!='cost':np.testing.assert_array_equal(a[k],m[k])
        for k in b:np.testing.assert_array_equal(b[k],z[k])
        ref,t=generate();train=load('train')
        for k,v in d.items():np.testing.assert_array_equal(v,ref[k])
        for k,v in train.items():np.testing.assert_array_equal(v,t[k])
        x=runfit(initial(i),train,tick)
        for k in x:
            if k!='cost':np.testing.assert_array_equal(x[k],m[k])
        p=previous(U,f'fit{i}',f'fit{i}.npz');np.testing.assert_array_equal(m['after'][3],p['gate'][1]);np.testing.assert_array_equal(m['after'][4],p['replay'][1])
    return stats(d,m,z)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(row['passed'] for row in rows),scores=[dict(identified=r['identified'],score=r['results']['select']) for r in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
