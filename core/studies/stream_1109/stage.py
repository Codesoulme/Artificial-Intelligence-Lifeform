import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
T='retrieve_1107'


def prepare():
    from stream1109 import make
    h=previous(T,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in ('solver.py','access.py','task.py','train.py','regression.py','transfer1106.py'))
    assert previous('span_1108','audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']+save('lessons',**make())


def bank(i):return previous(T,f'fit{i}',f'bank{i}.npz')


def fit(i):
    from stream1109 import simulate,ARMS
    locked();w,cost=simulate(bank(i),load('lessons'),tick)
    return save(f'params{i}',**{k:w[k][-1] for k in ARMS})+save(f'trace{i}',**w,cost=cost)


def cold(i):
    import numpy as np
    from transfer1106 import actual
    locked();assert require(f'fit{i}')['pid']!=os.getpid();corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py';p,_,_=solver.core.model(i)
    q=bank(i)['q'][load('lessons')['ix']];w=load(f'params{i}');w['initial']=None;w['swap']=w['split'][np.arange(len(q))^1]
    return save(f'read{i}',**{k:actual(p,slow197,spora189,q,v,False,tick) for k,v in w.items()})


def report(i,verify=False):
    import numpy as np
    from stream1109 import make,simulate,stats,ARMS
    for k in (f'fit{i}',f'read{i}'):require(k)
    a=bank(i);d=load('lessons');w=load(f'trace{i}');cost=w.pop('cost');assert cost.min()>0
    if verify:
        assert all(np.array_equal(v,d[k]) for k,v in make().items());ref,_=simulate(a,d,tick);last=load(f'params{i}')
        assert ref.keys()==w.keys() and all(np.array_equal(v,w[k]) for k,v in ref.items()) and all(np.array_equal(w[k][-1],last[k]) for k in ARMS)
        for k in ('cap','capfast'):assert np.max(np.linalg.norm(w[k].astype(float),axis=(2,3)))<=3.6
    return stats(a,d,w,cost,load(f'read{i}'))


def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']


def audit():
    locked();require('score');r=data('report.json');assert len(r)==3
    for i,row in enumerate(r):assert row==report(i,True)
    emit('audit.json',dict(passed=all(m['passed'] for m in r),scores=[dict(acc=m['acc'],same=m['same'],main=m['results']['split']) for m in r]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
