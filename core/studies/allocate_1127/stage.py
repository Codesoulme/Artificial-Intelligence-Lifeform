import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
U='route_1116';T='update_1112';P='preserve_1111';S='extent_1124';A='lattice_1125'

def prior(i):return previous(U,f'fit{i}',f'params{i}.npz')['w']
def bank(i):return previous(T,f'fit{i}',f'bank{i}.npz')
def inputs():return previous(S,'prepare','inputs.npz')
def sim():return previous(S,'prepare','world.npz')
def flags():return previous(A,'fit0','fit0.npz')['impact'][:,:,6]

V='restore_1126'

def reference(i):return previous(V,f'fit{i}',f'fit{i}.npz')

def prepare():
    h=previous(V,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in h if k.endswith('.py') and k not in ('guard.py','stage.py'))
    assert not previous(V,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']

def learn(i):
    from allocate1127 import allocate
    return allocate(bank(i),prior(i),inputs(),flags(),reference(i)['protectedgoal'],sim()['old'],tick)

def fit(i):
    locked();out=learn(i);return save(f'params{i}',w=out.pop('w'))+save(f'fit{i}',**out)

def cold(i):
    from extent1124 import cold as actual
    from preserve1111 import replace
    locked();assert require(f'fit{i}')['pid']!=os.getpid();corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py'
    p,_,_=solver.core.model(i);m=previous(P,f'fit{i}',f'fit{i}.npz');params=replace(p,m['w'][1],m['right'][2])
    return save(f'read{i}',z=actual(params,spora189,slow197,bank(i),inputs(),load(f'params{i}')['w'],tick))

def report(i,verify=False):
    import numpy as np
    from allocate1127 import stats,allocate
    for k in (f'fit{i}',f'read{i}'):require(k)
    o=load(f'fit{i}');z=load(f'read{i}')['z'];d=inputs();f=flags();world=sim();prev=reference(i)
    orig=previous(U,f'read{i}',f'read{i}.npz')['canonicalown']
    if verify:
        ref=learn(i);merged=dict(**o,**load(f'params{i}'))
        for k,v in ref.items():np.testing.assert_array_equal(v,merged[k])
        alt=allocate(bank(i),prior(i),d,f,prev['protectedgoal'],(world['old']+1)%4,tick)
        for k in ('w','compact','ordered','fixed'):np.testing.assert_array_equal(alt[k],ref[k])
        np.testing.assert_array_equal(o['before'],orig.argmax(-1))
    return stats(world,f,d,o,z,prev,orig)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(r['passed'] for r in rows),scores=[{k:v['compact']['correct'] for k,v in r['results'].items()} for r in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
