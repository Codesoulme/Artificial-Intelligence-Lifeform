import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
U='polarity_1120'

def prepare():
    from state1121 import examples
    h=previous(U,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in ('access.py','task.py'))
    assert not previous(U,'audit','audit.json')['passed']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')})
    d=examples();mask=d['group']<=1
    return ['lock.json']+save('train',**{k:v[mask] for k,v in d.items() if k!='text'})+save('queries',x=d['x'])+save('exam',y=d['y'],group=d['group'],text=d['text'])

def fit(i):
    from state1121 import learn
    locked();m,d=learn(load('train'),i,tick)
    return save(f'fit{i}',**m)+save(f'meta{i}',**d)

def cold(i):
    from state1121 import predict
    locked();assert require(f'fit{i}')['pid']!=os.getpid();return save(f'read{i}',**predict(load('queries')['x'],load(f'fit{i}')))

def report(i,verify=False):
    import numpy as np
    from state1121 import stats,learn,examples,predict
    for k in (f'fit{i}',f'read{i}'):require(k)
    m=load(f'fit{i}');z=load(f'read{i}');meta=load(f'meta{i}');d=dict(**load('queries'),**load('exam'))
    if verify:
        train=load('train');ref=examples()
        for k,v in d.items():np.testing.assert_array_equal(v,ref[k])
        for k,v in train.items():np.testing.assert_array_equal(v,ref[k][ref['group']<=1])
        truth,_=learn(train,i,tick)
        for k,v in truth.items():np.testing.assert_array_equal(v,m[k])
        for k,v in predict(d['x'],m).items():np.testing.assert_array_equal(v,z[k])
    return stats(d,z,meta,m)

def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):assert row==report(i,True)
    emit('audit.json',dict(passed=all(r['passed'] for r in rows),transfer=all(r['transfer'] for r in rows),scores=[r['results']['gate']['acc'] for r in rows]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
