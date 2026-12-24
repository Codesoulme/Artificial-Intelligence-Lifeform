import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
P='preserve_1111';T='retrieve_1107'

def prepare():
    from update1112 import lessons
    h=previous(P,'prepare','lock.json')
    assert all(meter.sha(H/k)==h[k] for k in ('solver.py','access.py','task.py','train.py','regression.py','transfer1106.py','margin.py','condition1110.py','preserve1111.py'))
    assert meter.sha(H/'stream1109.py')==previous('stream_1109','prepare','lock.json')['stream1109.py']
    assert previous(P,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')})
    d=lessons();return ['lock.json']+save('teach',values=d['values'])+save('exam',ix=d['ix'])+save('answers',truth=d['truth'])

def network(i):
    from preserve1111 import replace
    corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py'
    p,_,_=solver.core.model(i);m=previous(P,f'fit{i}',f'fit{i}.npz')
    return replace(p,m['w'][1],m['right'][2]),slow197,spora189

def fit(i):
    import numpy as np
    from update1112 import simulate,whitening,ARMS
    from train import project
    locked();p,_,net=network(i);q=previous(T,f'fit{i}',f'bank{i}.npz')['q']
    x,b,f,_=project(p,q.reshape(8,12,10),net);x=(x*f).reshape(96,96)[:,64:]
    r=p['m4.out']@(p['final'].astype(float)[:,None]*p['tokens'][1:5].T)
    bank=dict(x=x,b=b.reshape(96,4),r=r,white=whitening(x),q=q)
    w,cost=simulate(bank,load('teach')['values'],tick)
    return save(f'bank{i}',**bank)+save(f'trace{i}',**w,cost=cost)+save(f'params{i}',**{k:w[k][-1] for k in ARMS})

def cold(i):
    import numpy as np
    from transfer1106 import actual
    locked();assert require(f'fit{i}')['pid']!=os.getpid();p,slow,net=network(i)
    q=load(f'bank{i}')['q'][load('exam')['ix']];w=load(f'params{i}');w['initial']=None;w['swap']=w['mask'][np.arange(len(q))^1]
    return save(f'read{i}',**{k:actual(p,slow,net,q,v,False,tick) for k,v in w.items()})

def report(i,verify=False):
    import numpy as np
    from update1112 import simulate,lessons,stats,ARMS
    for k in (f'fit{i}',f'read{i}'):require(k)
    bank=load(f'bank{i}');d=dict(**load('teach'),**load('exam'),**load('answers'));w=load(f'trace{i}');cost=w.pop('cost');assert cost.min()>0
    if verify:
        assert all(np.array_equal(v,d[k]) for k,v in lessons().items())
        ref,_=simulate(bank,d['values'],tick);last=load(f'params{i}')
        assert ref.keys()==w.keys() and all(np.array_equal(v,w[k]) for k,v in ref.items()) and all(np.array_equal(w[k][-1],last[k]) for k in ARMS)
    return stats(bank,d,w,cost,load(f'read{i}'))

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(m['passed'] for m in rows),scores=[{k:v['correct'] for k,v in m['results'].items()} for m in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
