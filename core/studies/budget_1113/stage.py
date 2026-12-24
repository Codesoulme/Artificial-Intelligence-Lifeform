import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
P='preserve_1111';T='update_1112'

def prepare():
    from update1112 import lessons
    h=previous(T,'prepare','lock.json')
    assert all(meter.sha(H/k)==h[k] for k in ('solver.py','access.py','task.py','train.py','regression.py','transfer1106.py','margin.py','condition1110.py','preserve1111.py','update1112.py'))
    assert meter.sha(H/'stream1109.py')==previous('stream_1109','prepare','lock.json')['stream1109.py']
    assert previous(P,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')})
    return ['lock.json']

def network(i):
    from preserve1111 import replace
    corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py'
    p,_,_=solver.core.model(i);m=previous(P,f'fit{i}',f'fit{i}.npz')
    return replace(p,m['w'][1],m['right'][2]),slow197,spora189

def bank_data(i):return previous(T,f'fit{i}',f'bank{i}.npz')

def lesson_data(k):return previous(T,'prepare',k+'.npz')

def fit(i):
    from budget1113 import simulate,ARMS,lower
    locked();bank=bank_data(i);w,cost=simulate(bank,lesson_data('teach')['values'],tick)
    bounds=lower(bank,w['table_end'],tick)
    return save(f'trace{i}',**w,cost=cost,bounds=bounds)+save(f'params{i}',**{k:w[k][-1] for k in ARMS})

def cold(i):
    import numpy as np
    from transfer1106 import actual
    locked();assert require(f'fit{i}')['pid']!=os.getpid();p,slow,net=network(i)
    q=bank_data(i)['q'][lesson_data('exam')['ix']];w=load(f'params{i}');w['initial']=None;w['swap']=w['mask'][np.arange(len(q))^1]
    return save(f'read{i}',**{k:actual(p,slow,net,q,v,False,tick) for k,v in w.items()})

def report(i,verify=False):
    import numpy as np
    from update1112 import lessons
    from budget1113 import simulate,stats,ARMS,lower
    for k in (f'fit{i}',f'read{i}'):require(k)
    bank=bank_data(i);d=dict(**lesson_data('teach'),**lesson_data('exam'),**lesson_data('answers'));w=load(f'trace{i}');bounds=w.pop('bounds');cost=w.pop('cost');assert cost.min()>0
    if verify:
        assert all(np.array_equal(v,d[k]) for k,v in lessons().items())
        np.testing.assert_array_equal(bounds,lower(bank,d['truth'][-1],tick))
        ref,_=simulate(bank,d['values'],tick);last=load(f'params{i}')
        assert ref.keys()==w.keys() and all(np.array_equal(v,w[k]) for k,v in ref.items()) and all(np.array_equal(w[k][-1],last[k]) for k in ARMS)
    return stats(bank,d,w,cost,load(f'read{i}'),previous(T,f'read{i}',f'read{i}.npz'),bounds)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(m['passed'] for m in rows),scores=[{k:v['correct'] for k,v in m['results'].items()} for m in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
