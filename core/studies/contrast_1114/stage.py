import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
P='budget_1113';T='update_1112'

def prepare():
    from contrast1114 import create
    h=previous(P,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in ('task.py','access.py','margin.py','stream1109.py','budget1113.py'))
    assert not previous(P,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')})
    return ['lock.json']+save('cases',**create(),course=previous(T,'prepare','answers.npz')['truth'][-1])

def bank(i):return previous(T,f'fit{i}',f'bank{i}.npz')

def fit(i,small):
    from contrast1114 import check_bank,evaluate
    locked();a=bank(i);check_bank(a);name=('read' if small else 'fit')+str(i)
    return save(name,**evaluate(a,load('cases'),.1 if small else 1.,tick))

def report(i,verify=False):
    import numpy as np
    from contrast1114 import summarize,create,ARMS,two_rows
    a=bank(i);d=load('cases');prior=previous(P,f'fit{i}',f'trace{i}.npz');results=[]
    for j,n in enumerate((f'fit{i}',f'read{i}')):
        require(n);v=load(n);results.append(v)
        if verify:
            ref=dict(create(),course=previous(T,'prepare','answers.npz')['truth'][-1]);b=a['b']*(.1 if j else 1.)
            for k in ARMS:
                tick();np.testing.assert_array_equal(ref[k],d[k]);w=v[k+'w'];assert np.max(np.linalg.norm(w.astype(float),axis=(1,2)))<=3.6
                scores=b+a['x']@(w.astype(float)@a['r']);np.testing.assert_array_equal((scores.argmax(-1)==ref[k]).sum(1),v[k])
                np.testing.assert_array_equal(two_rows(dict(a,b=b),ref[k]),v[k+'pair'])
    return summarize(a,d,results,prior)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',{k:all(v[k] for v in rows) for k in ('conflict_supported','bias_supported')});return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:fit(i,mode=='read'))
