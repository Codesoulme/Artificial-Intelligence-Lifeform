import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
P='preserve_1111';T='update_1112';B='budget_1113';O='offset_1115'

def prepare():
    h=previous(O,'prepare','lock.json')
    assert all(meter.sha(H/k)==h[k] for k in h if k.endswith('.py') and k not in ('guard.py','stage.py'))
    assert not previous(O,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']

def bank(i):return previous(T,f'fit{i}',f'bank{i}.npz')
def lessons():return previous(T,'prepare','teach.npz')['values']

def fit(i):
    from route1116 import teach
    locked();d=teach(bank(i),lessons(),tick)
    return save(f'trace{i}',**d)+save(f'params{i}',w=d['w'][-1])

def cold(i):
    import numpy as np
    from route1116 import forward
    from preserve1111 import replace
    locked();assert require(f'fit{i}')['pid']!=os.getpid();corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py'
    p,mask,form=solver.core.model(i);m=previous(P,f'fit{i}',f'fit{i}.npz');params=replace(p,m['w'][1],m['right'][2])
    q=previous(O,f'fit{i}',f'questions{i}.npz');q.pop('old')
    for t in ('first','second'):np.testing.assert_array_equal(solver.core.writer.rewrite(q[t],mask,form,'ordered'),q['canonical'])
    z=forward(params,slow197,spora189,bank(i),q,load(f'params{i}')['w'],tick)
    return save(f'read{i}',**z)

def report(i,verify=False):
    import numpy as np
    from route1116 import teach,stats
    for k in (f'fit{i}',f'read{i}'):require(k)
    a=bank(i);d=load(f'trace{i}');z=load(f'read{i}')
    if verify:
        ref=teach(a,lessons(),tick)
        for k in ('w','table','norm'):np.testing.assert_array_equal(d[k],ref[k])
        np.testing.assert_array_equal(d['w'][-1],load(f'params{i}')['w'])
    ix=previous(T,'prepare','exam.npz')['ix'];y=previous(T,'prepare','answers.npz')['truth']
    public=previous(B,f'read{i}',f'read{i}.npz')['initial'];unseen=previous(O,f'read{i}',f'read{i}.npz')['priorpublic']
    return stats(a,d,z,ix,y,public,unseen)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(m['passed'] for m in rows),scores=[m['scores'] for m in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
