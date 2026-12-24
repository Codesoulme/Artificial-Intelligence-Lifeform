import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
C='condition_1110';P='probe_1025';O='consolidation_1024'

def prepare():
    h=previous(C,'prepare','lock.json')
    assert all(meter.sha(H/k)==h[k] for k in ('solver.py','access.py','task.py','train.py','regression.py','transfer1106.py','margin.py','condition1110.py'))
    assert not previous(C,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')})
    return ['lock.json']

def network(i):
    corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py'
    return (*solver.core.model(i),slow197,spora189)

def labels():return previous(P,'prepare','labels.npz')['y']

def fit(i):
    import numpy as np
    from condition1110 import collect
    from preserve1111 import ARMS,calibrate,project,personal
    locked();p,mask,_,slow,net=network(i)
    ref=previous(C,f'fit{i}',f'fit{i}.npz');old=ref['inputs'];w=ref['weights'][[0,2]]
    b0=np.concatenate([p[f'm4.P{j}b'] for j in range(2)])
    right=calibrate(old,*w,b0)
    q=previous(P,f'fit{i}',f'input{i}.npz')['q'][0]
    prior=previous(O,f'fit{i}',f'fit{i}.npz')['q']
    def names(u):return set(map(tuple,u[mask[u]].reshape(-1,3)[:,1:]))
    assert not names(q)&names(prior)
    new=collect(p,q,net,tick);y=labels();d=dict(old=old,w=w,right=right)
    for j,k in enumerate(ARMS):
        a=w[int(j>0)]
        for t,u in [('old',old),('new',new)]:
            x,b,r=project(p,u,w[0],b0,a,right[j]);d[k+t]=b.reshape(16,16,4)
        if j>=2:
            d[k+'x']=x.reshape(16,16,32);d['r']=r
            d.update({k+l:v for l,v in personal(d[k+'x'],d[k+'new'],r,y,tick).items()})
    return save(f'fit{i}',**d)+save(f'questions{i}',old=prior,new=q)

def cold(i):
    import numpy as np
    from preserve1111 import ARMS,replace
    from transfer1106 import actual
    locked();assert require(f'fit{i}')['pid']!=os.getpid()
    p,_,_,slow,net=network(i);q=load(f'questions{i}');d=load(f'fit{i}');out={}
    for j,k in enumerate(ARMS):
        params=replace(p,d['w'][int(j>0)],d['right'][j])
        for t in ('old','new'):out[k+t]=actual(params,slow,net,q[t],None,False,tick)
        if j>=2:out[k]=actual(params,slow,net,q['new'],d[k+'delta'],False,tick)
        if k=='distill':out['swap']=actual(params,slow,net,q['new'],d[k+'delta'][np.arange(16)^1],False,tick)
    return save(f'read{i}',**out)

def report(i,verify=False):
    from preserve1111 import stats
    for k in (f'fit{i}',f'read{i}'):require(k)
    ctrl=previous(C,f'read{i}',f'read{i}.npz')
    return stats(load(f'fit{i}'),load(f'read{i}'),ctrl,labels(),tick,verify)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(v['passed'] for v in rows),scores=[v['results']['distill'] for v in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
