import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
U='route_1116';T='update_1112';P='preserve_1111'

def prior(i):return previous(U,f'fit{i}',f'params{i}.npz')['w']
def bank(i):return previous(T,f'fit{i}',f'bank{i}.npz')

def prepare():
    import numpy as np
    from extent1124 import design,world
    h=previous(U,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in h if k.endswith('.py') and k not in ('guard.py','stage.py'))
    assert not previous('scope_1123','audit','audit.json')['transfer']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')})
    d=design(previous(T,'prepare','exam.npz')['ix']);y=previous(T,'prepare','answers.npz')['truth'][-1][np.arange(24)[:,None],d['ix']]
    return ['lock.json']+save('inputs',**d)+save('world',**world(d,y))

def fit(i):
    from extent1124 import select,apply
    locked();d=load('inputs');sim=load('world');m=select(d,sim,tick);out=apply(bank(i),prior(i),d,sim,m,tick)
    return save(f'params{i}',w=out.pop('w'))+save(f'moves{i}',**m)+save(f'fit{i}',**out)

def cold(i):
    from extent1124 import cold as actual
    from preserve1111 import replace
    locked();assert require(f'fit{i}')['pid']!=os.getpid();corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py'
    p,_,_=solver.core.model(i);m=previous(P,f'fit{i}',f'fit{i}.npz');params=replace(p,m['w'][1],m['right'][2])
    return save(f'read{i}',z=actual(params,spora189,slow197,bank(i),load('inputs'),load(f'params{i}')['w'],tick))

def report(i,verify=False):
    import numpy as np
    from extent1124 import select,apply,stats,world,design
    for k in (f'fit{i}',f'read{i}'):require(k)
    m=load(f'moves{i}');out=load(f'fit{i}');z=load(f'read{i}')['z'];d=load('inputs');sim=load('world')
    if verify:
        ref=design(previous(T,'prepare','exam.npz')['ix']);y=previous(T,'prepare','answers.npz')['truth'][-1][np.arange(24)[:,None],ref['ix']]
        moves=select(d,sim,tick);new=apply(bank(i),prior(i),d,sim,moves,tick)
        for a,b in ((ref,d),(world(ref,y),sim),(moves,m),(new,dict(**out,**load(f'params{i}')))):
            for k in a:np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(out['before'],previous(U,f'read{i}',f'read{i}.npz')['canonicalown'].argmax(-1))
    return stats(d,sim,m,out,z)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(r['passed'] for r in rows),transfer=all(r['transfer'] for r in rows),scores=[{k:v['active']['correct'] for k,v in r['results'].items()} for r in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
