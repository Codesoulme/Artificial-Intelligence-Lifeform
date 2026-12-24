import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
T='update_1112';U='boundary_1117'

def table():return previous(T,'prepare','answers.npz')['truth'][-1]

def prepare():
    from binding1118 import samples
    h=previous(U,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in h if k.endswith('.py') and k not in ('guard.py','stage.py'))
    assert previous(U,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')})
    d=samples(table());return ['lock.json']+save('phrases',text=d.pop('text'))+save('labels',**d)

def fit(i):
    from binding1118 import fit as train
    locked();return save(f'fit{i}',**train())

def cold(i):
    from binding1118 import predict
    locked();assert require(f'fit{i}')['pid']!=os.getpid();old=previous(U,f'fit{i}',f'fit{i}.npz')
    return save(f'read{i}',**predict(load(f'fit{i}'),old,load('phrases')['text'],tick))

def report(i,verify=False):
    import numpy as np
    from binding1118 import stats,fit as train,samples,predict
    for k in (f'fit{i}',f'read{i}'):require(k)
    d=load('labels');z=load(f'read{i}');m=load(f'fit{i}');tab=table()
    if verify:
        ref=samples(tab);np.testing.assert_array_equal(ref['text'],load('phrases')['text'])
        for k,v in d.items():np.testing.assert_array_equal(v,ref[k])
        for k,v in train().items():np.testing.assert_array_equal(v,m[k])
        other=predict(m,previous(U,f'fit{i}',f'fit{i}.npz'),ref['text'],tick)
        for k,v in other.items():np.testing.assert_array_equal(v,z[k])
    return stats(d,z,tab)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(row['passed'] for row in rows),same=rows[0]==rows[1]==rows[2],scores={k:v['bound'] for k,v in rows[0]['results'].items()}));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
