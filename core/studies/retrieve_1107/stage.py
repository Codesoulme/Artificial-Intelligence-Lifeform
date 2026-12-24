import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
T='transfer_1106';P='probe_1025'


def prepare():
    h=previous(T,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in ('solver.py','access.py','task.py','train.py','regression.py','transfer1106.py'))
    assert not previous(T,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']


def network(i):
    corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py'
    return (*solver.core.model(i),slow197,spora189)


def bank(i):
    import numpy as np
    from regression import features
    from retrieve1107 import vocabulary
    locked();p,mask,form,_,net=network(i);import solver
    q=solver.core.writer.rewrite(vocabulary(),mask,form,'ordered');x,b,inv=features(p,q,net,tick,np.ones(96))
    r=p['m4.out']@(p['final'].astype(float)[:,None]*p['tokens'][1:5].T)
    return save(f'bank{i}',q=q.reshape(96,10),x=x.reshape(96,96),b=b.reshape(96,4),r=r)


def retrieve(i):
    from retrieve1107 import select
    require(f'fit{i}');a=load(f'bank{i}');w=previous(T,f'fit{i}',f'fast{i}.npz')['delta']
    return select(a['x'],a['b'],a['r'],w,tick)


def fit(i):
    locked();w,m=retrieve(i);return save(f'slow{i}',**w)+save(f'diagnostic{i}',**m)


def queries(i):return previous(P,f'fit{i}',f'input{i}.npz')['q'][0]


def cold(i):
    import numpy as np
    from transfer1106 import actual
    locked();assert require(f'fit{i+3}')['pid']!=os.getpid();p,_,_,slow,net=network(i);q=queries(i);w=load(f'slow{i}');w['swapped']=w['residual'][np.arange(16)^1]
    return save(f'read{i}',**{k:actual(p,slow,net,q,v,False,tick) for k,v in w.items()})


def report(i,verify=False):
    import numpy as np
    from retrieve1107 import assess,indices
    for k in (f'fit{i}',f'fit{i+3}',f'read{i}'):require(k)
    a=load(f'bank{i}');ix=indices(queries(i),a['q']);w=load(f'slow{i}');m=load(f'diagnostic{i}');y=previous(P,'prepare','labels.npz')['y'];prior=previous(T,f'read{i}',f'read{i}.npz')
    if verify:
        for ref,d in zip(retrieve(i),(w,m)):
            assert ref.keys()==d.keys() and all(np.array_equal(v,d[k]) for k,v in ref.items())
        h=previous(T,f'fit{i}',f'features{i}.npz');np.testing.assert_allclose(h['x'],a['x'][ix],rtol=1e-5,atol=1e-5)
    return assess(ix,y,a,w,m,load(f'read{i}'),prior)


def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']


def audit():
    locked();require('score');r=data('report.json');assert len(r)==3
    for i,row in enumerate(r):assert row==report(i,True)
    emit('audit.json',dict(passed=all(m['passed'] for m in r),scores=[{k:v[k] for k in ('selected','counts','bounds')} for v in r]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else (bank(i) if i<3 else fit(i-3)))
