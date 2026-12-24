import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
T='update_1112';U='route_1116';P='preserve_1111'

def prepare():
    from boundary1117 import generate
    h=previous(U,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in h if k.endswith('.py') and k not in ('guard.py','stage.py'))
    assert previous(U,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')})
    d=generate(previous(T,'prepare','exam.npz')['ix']);return ['lock.json']+save('train',words=d.pop('teach'))+save('queries',words=d.pop('queries'))+save('groups',**d)

def network(i):
    from preserve1111 import replace
    corelib();import solver,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py'
    p,mask,form=solver.core.model(i);m=previous(P,f'fit{i}',f'fit{i}.npz')
    return replace(p,m['w'][1],m['right'][2]),mask,form,spora189,solver.core.writer

def fit(i):
    from boundary1117 import fit as train
    locked();_,mask,_,_,_=network(i)
    return save(f'fit{i}',mask=mask,**train(load('train')['words'],mask))

def cold(i):
    import numpy as np
    from boundary1117 import infer
    locked();assert require(f'fit{i}')['pid']!=os.getpid();p,mask,form,net,writer=network(i)
    m=load(f'fit{i}');np.testing.assert_array_equal(mask,m['mask'])
    bank=previous(T,f'fit{i}',f'bank{i}.npz');z=infer(m,p,mask,form,net,writer,bank,load('queries')['words'],tick)
    return save(f'read{i}',**z)

def report(i,verify=False):
    import numpy as np
    from boundary1117 import generate,fit as train,report as stats
    for k in (f'fit{i}',f'read{i}'):require(k)
    d=load('groups');z=load(f'read{i}');m=load(f'fit{i}')
    table=previous(T,'prepare','answers.npz')['truth'][-1];w=previous(U,f'fit{i}',f'params{i}.npz')['w']
    if verify:
        ref=generate(previous(T,'prepare','exam.npz')['ix']);np.testing.assert_array_equal(ref['queries'],load('queries')['words'])
        for k,v in d.items():np.testing.assert_array_equal(v,ref[k])
        for k,v in train(ref['teach'],m['mask']).items():np.testing.assert_array_equal(v,m[k])
        np.testing.assert_array_equal(table,previous(U,f'fit{i}',f'trace{i}.npz')['table'])
    return stats(z,d,table,w)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(row['passed'] for row in rows),scores=[{k:v['passed'] for k,v in row['results'].items()} for row in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
