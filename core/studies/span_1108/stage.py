import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
T='retrieve_1107'


def prepare():
    from span1108 import lessons
    h=previous(T,'prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in ('solver.py','access.py','task.py','train.py','regression.py','transfer1106.py','retrieve1107.py'))
    assert len(previous(T,'audit','audit.json')['scores'])==3
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']+save('lessons',**lessons())


def bank(i):return previous(T,f'fit{i}',f'bank{i}.npz')


def fit(i):
    from span1108 import teach,reference
    locked();a=bank(i);d=load('lessons');w=teach(a,d,tick)
    return save(f'fast{i}',**w)+save(f'oracle{i}',**reference(a,d,w))


def recover(i):
    from span1108 import recover as extract
    locked();assert require(f'fit{i}')['pid']!=os.getpid();u,m=extract(bank(i),load(f'fast{i}'),tick)
    return save(f'slow{i}',**u)+save(f'diag{i}',**m)


def cold(i):
    import numpy as np
    from transfer1106 import actual
    from span1108 import KINDS
    locked();assert require(f'fit{i+3}')['pid']!=os.getpid();require(f'fit{i}')
    corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py';p,_,_=solver.core.model(i)
    q=bank(i)['q'][load('lessons')['ix']];w=load(f'fast{i}');m=load(f'slow{i}');oracle=load(f'oracle{i}')
    def read(z,fast=False):return actual(p,slow197,spora189,q,z,fast,tick)
    out={'initial':read(None)}
    for k in KINDS:
        out[k]=read(w[k],True);out[k+'white']=read(m[k+'white']);out[k+'swap']=read(m[k+'white'][np.arange(32)^1]);out[k+'oracle']=read(oracle[k+'oracle'])
    return save(f'read{i}',**out)


def report(i,verify=False):
    import numpy as np
    from span1108 import lessons,teach,recover,reference,stats
    for k in (f'fit{i}',f'fit{i+3}',f'read{i}'):require(k)
    a=bank(i);d=load('lessons');w=load(f'fast{i}');m=load(f'slow{i}');sel=load(f'diag{i}');oracle=load(f'oracle{i}')
    if verify:
        refs=(lessons(),teach(a,d,tick),*recover(a,w,tick),reference(a,d,w))
        for ref,obs in zip(refs,(d,w,m,sel,oracle),strict=True):
            assert ref.keys()==obs.keys() and all(np.array_equal(v,obs[k]) for k,v in ref.items())
    return stats(a,d,w,m,sel,oracle,load(f'read{i}'),tick)


def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']


def audit():
    locked();require('score');r=data('report.json');assert len(r)==3
    for i,row in enumerate(r):assert row==report(i,True)
    emit('audit.json',dict(passed=all(m['passed'] for m in r),scores=[{k:dict(acc=v['accuracy'][k+'white'],recall=v['retrieval']['white']['recall'],fp=v['retrieval']['white']['fp'],flips=v['flips'],error=v['max_error']) for k,v in row['results'].items()} for row in r]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else (fit(i) if i<3 else recover(i-3)))
