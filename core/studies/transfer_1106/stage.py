import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
P='probe_1025';O='consolidation_1024'


def prepare():
    h=previous(P,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in ('solver.py','access.py','task.py','train.py','regression.py'))
    assert previous('posterior_1105','audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']


def network(i):
    corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py'
    return (*solver.core.model(i),slow197,spora189)


def queries(i):return previous(P,f'fit{i}',f'input{i}.npz')['q'][0]
def labels():return previous(P,'prepare','labels.npz')['y']
def source(i):
    d=previous(O,f'fit{i}',f'fit{i}.npz');return d['x']*d['fac'][:,None,:]


def learn(i):
    import numpy as np
    from regression import features
    from transfer1106 import teach
    locked();p,mask,_,slow,net=network(i);q=queries(i);prior=previous(O,f'fit{i}',f'fit{i}.npz')['q']
    def names(u):return set(map(tuple,u[mask[u]].reshape(-1,3)[:,1:]))
    assert not names(prior)&names(q)
    x,b,inv=features(p,q,net,tick,np.ones(96));r=p['m4.out']@(p['final'].astype(float)[:,None]*p['tokens'][1:5].T)
    np.testing.assert_allclose(inv@r,np.eye(4),atol=1e-9)
    return save(f'fast{i}',delta=teach(x,b,labels(),inv))+save(f'features{i}',x=x,b=b,r=r,inv=inv)


def consolidate(i):
    from transfer1106 import move
    locked();assert require(f'fit{i}')['pid']!=os.getpid();arms,mat=move(source(i),load(f'features{i}')['x'],load(f'fast{i}')['delta'])
    return save(f'slow{i}',**arms)+save(f'map{i}',matrix=mat)


def cold(i):
    import numpy as np
    from transfer1106 import actual,ARMS
    locked();assert require(f'fit{i+3}')['pid']!=os.getpid();require(f'fit{i}');p,_,_,slow,net=network(i);q=queries(i);moves=load(f'slow{i}');out={}
    for k in ARMS:
        tick()
        if k=='teacher':delta=load(f'fast{i}')['delta']
        elif k=='swap':delta=moves['public'][np.arange(16)^1]
        else:delta=moves.get(k)
        out[k]=actual(p,slow,net,q,delta,k=='teacher',tick)
    return save(f'read{i}',**out)


def report(i,verify=False):
    import numpy as np
    from transfer1106 import teach,move,stats
    for k in (f'fit{i}',f'fit{i+3}',f'read{i}'):require(k)
    d=load(f'features{i}');teacher=load(f'fast{i}')['delta'];old=source(i);arms=load(f'slow{i}');op=load(f'map{i}')['matrix'];y=labels()
    if verify:
        assert np.array_equal(teacher,teach(d['x'],d['b'],y,d['inv']))
        ref,mat=move(old,d['x'],teacher);assert np.array_equal(op,mat) and all(np.array_equal(v,arms[k]) for k,v in ref.items())
        old2=old.reshape(-1,96);ls=np.linalg.lstsq(old2[:,64:],old2[:,:64],rcond=None)[0]
        np.testing.assert_allclose(ls,op,atol=1e-9,rtol=1e-9)
    return stats(y,load(f'read{i}'),arms,teacher,d['x'],d['b'],d['r'],op,old,tick)


def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']


def audit():
    locked();require('score');r=data('report.json');assert len(r)==3
    for i,row in enumerate(r):assert row==report(i,True)
    emit('audit.json',dict(passed=all(m['passed'] for m in r),scores=[{k:v[k] for k in ('counts','seen','unseen','loss','flips')} for v in r]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else (learn(i) if i<3 else consolidate(i-3)))
