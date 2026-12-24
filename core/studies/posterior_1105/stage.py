import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
P='curriculum_1104';FILES=('first','visits','judge')


def same(a,b):
    import numpy as np
    return a.keys()==b.keys() and all(np.array_equal(v,b[k]) for k,v in a.items())


def material(j):
    from curriculum1104 import generate
    import numpy as np
    seed=110498 if j==0 else 110598
    std=generate(seed,192);ext=generate(seed,192,True)
    for d,e in zip(std,ext):
        assert all(np.array_equal(d[k],e[k]) for k in d if not k.startswith('wave'))
        if not j:assert same(d,previous(P,'prepare',FILES[next(t for t,v in enumerate(std) if v is d)]+'1.npz'))
        d['outside']=e['wave']
    return std


def prepare():
    h=previous(P,'prepare','lock.json');assert all(h[k]==meter.sha(H/k) for k in ('response1085.py','experience_bank.py','task.py','access.py'))
    src=R/P/'curriculum1104.py';assert meter.sha(src)==h[src.name]
    assert src.read_text(encoding='utf8').replace('def generate(seed,n):','def generate(seed,n,outside=False):').replace('omega=rng.uniform(3,7,(n,4))','omega=rng.uniform(7.5,10.5,(n,4)) if outside else rng.uniform(3,7,(n,4))')==(H/src.name).read_text(encoding='utf8')
    assert previous(P,'audit','audit.json')['passed'] is False
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});files=['lock.json']
    for j in range(2):
        for k,v in zip(FILES,material(j)):files+=save(f'{k}{j}',**v)
    return files


def simulate(i,j,verify=False):
    import numpy as np
    from posterior1105 import CASES,train
    first=load(f'first{j}');d=load(f'visits{j}');out={}
    for mix,key in enumerate(('average','posterior')):
        path,routes,size=train(first,d,CASES[i],mix,tick)
        out[key]=path;out[key+'idx']=routes;out[key+'bytes']=np.array(size)
    return out


def fit(i):
    locked();files=[]
    for j in range(2):files+=save(f's{i}{j}',**simulate(i,j))
    return files


def actions(i,j):
    from posterior1105 import CASES,readout,predict
    import numpy as np
    first=load(f'first{j}');d=load(f'visits{j}');state=load(f's{i}{j}');out={};k=CASES[i]
    for mix,key in enumerate(('average','posterior')):out[key+k]=readout(state[key],first,d,mix,tick)
    for t in range(3):
        p=previous(P,f'fit{t}',f'public{t}1.npz');out[f'net{t}'+k]=predict(p,first,d,k,tick)[0]
        if not j and i<2:assert np.array_equal(out[f'net{t}'+k],previous(P,f'read{t}',f'read{t}.npz')['11'+k])
    return out


def cold(i):
    locked();assert require(f'fit{i}')['pid']!=os.getpid();files=[]
    for j in range(2):files+=save(f'a{i}{j}',**actions(i,j))
    return files


def report(verify=False):
    from posterior1105 import measure
    r={}
    for j,label in enumerate(('development','fresh')):
        a={}
        for i in range(3):
            require(f'fit{i}');require(f'read{i}');v=load(f'a{i}{j}');a.update(v)
            if verify:assert same(simulate(i,j),load(f's{i}{j}')) and same(actions(i,j),v)
        r[label]=measure(a,load(f'judge{j}'))
    r['bytes']={k:int(v) for k,v in load('s00').items() if k.endswith('bytes')};return r


def score():
    locked();emit('report.json',report());return ['report.json']


def audit():
    import numpy as np
    from posterior1105 import basis,PRIOR
    locked();require('score');r=data('report.json')
    for j in range(2):
        for k,v in zip(FILES,material(j)):assert same(v,load(f'{k}{j}'))
    x=load('first1')['x'];a=basis(x,0);b=basis(x,1)
    np.testing.assert_allclose((a@a.swapaxes(-1,-2))[:,0],(PRIOR[None,:,None,None]*(b@b.swapaxes(-1,-2))).sum(1),atol=1e-12,rtol=1e-12)
    assert report(True)==r
    emit('audit.json',dict(passed=r['fresh']['passed'],scores={k:{name:v[0] for name,v in m['late'].items()} for k,m in r['fresh']['stats'].items()},sizes=r['bytes']));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:fit(i) if mode=='fit' else cold(i))
