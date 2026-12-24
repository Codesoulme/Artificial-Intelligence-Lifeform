import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
P='preserve_1111';T='update_1112';B='budget_1113';C='condition_1110'

def prepare():
    h=previous(B,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in ('solver.py','access.py','task.py','train.py','regression.py','transfer1106.py','margin.py','condition1110.py','preserve1111.py','stream1109.py','budget1113.py'))
    assert meter.sha(H/'retrieve1107.py')==previous('retrieve_1107','prepare','lock.json')['retrieve1107.py']
    assert not previous('contrast_1114','audit','audit.json')['conflict_supported']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']

def network(i):
    corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py'
    return (*solver.core.model(i),slow197,spora189)

def ix():return previous(T,'prepare','exam.npz')['ix']
def targets():return previous(T,'prepare','answers.npz')['truth'][-1]

def fit(i):
    import numpy as np
    from offset1115 import train,setup,calibrate,replace,solve_all,questions,ARMS
    locked();p,mask,form,_,net=network(i);import solver
    c=previous(C,f'fit{i}',f'fit{i}.npz');old=c['inputs'];w0,w=c['weights'][[0,2]].astype(float)
    s=setup(p,old,w);m=train(old,w0,w,c['ridge'],s,tick)
    b0=np.concatenate([p[f'm4.P{j}b'] for j in range(2)])
    right=np.stack([calibrate(old,w0,a,b0)[2] for a in m['weights']]);m['right']=right
    np.testing.assert_array_equal(right[0],previous(P,f'fit{i}',f'fit{i}.npz')['right'][2])
    q=previous(T,f'fit{i}',f'bank{i}.npz')['q'];qs=questions(q,ix());y=targets()
    for key in ('first','second'):np.testing.assert_array_equal(solver.core.writer.rewrite(qs[key],mask,form,'ordered'),qs['canonical'])
    qs['old']=previous('consolidation_1024',f'fit{i}',f'fit{i}.npz')['q']
    for j,k in enumerate(ARMS):
        params=replace(p,m['weights'][j],right[j]);out=solve_all(params,q,y,net,tick)
        m.update({k+n:v for n,v in out.items()})
    return save(f'fit{i}',**m,**s)+save(f'questions{i}',**qs)

def cold(i):
    from offset1115 import replace,ARMS
    from transfer1106 import actual
    locked();assert require(f'fit{i}')['pid']!=os.getpid();p,_,_,slow,net=network(i)
    q=load(f'questions{i}');m=load(f'fit{i}');out={}
    for j,k in enumerate(ARMS):
        params=replace(p,m['weights'][j],m['right'][j])
        for t in q:out[k+t]=actual(params,slow,net,q[t],None if t=='old' else m[k+'delta'],False,tick)
        out[k+'public']=actual(params,slow,net,q['hold'],None,False,tick)
    return save(f'read{i}',**out)

def report(i,verify=False):
    import numpy as np
    from offset1115 import train,stats
    for k in (f'fit{i}',f'read{i}'):require(k)
    m=load(f'fit{i}');z=load(f'read{i}')
    if verify:
        c=previous(C,f'fit{i}',f'fit{i}.npz');w0,w=c['weights'][[0,2]].astype(float)
        ref=train(c['inputs'],w0,w,c['ridge'],m,tick)
        for k,v in ref.items():np.testing.assert_array_equal(v,m[k])
    orig=previous(P,f'read{i}',f'read{i}.npz')['baseold'];baseline=previous(B,f'read{i}',f'read{i}.npz')['table']
    return stats(m,z,targets(),ix(),orig,baseline)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(m['passed'] for m in rows),scores=[m['results']['offset'] for m in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
