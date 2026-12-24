import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
P='portable_1102';FILES=('first','visits','judge')


def old(k):return previous(P,'prepare',k+'.npz')


def same(a,b):
    import numpy as np
    return a.keys()==b.keys() and all(np.array_equal(v,b[k]) for k,v in a.items())


def prepare():
    from curriculum1104 import generate
    import numpy as np
    h=previous(P,'prepare','lock.json');assert all(h[k]==meter.sha(H/k) for k in ('response1085.py','experience_bank.py','portable1102.py','task.py','access.py'))
    assert previous('attribution_1103','audit','audit.json')['passed'] is True
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});files=['lock.json']
    a,d,g=generate(110200,96);e=old('early');l=old('late');assert same(a,old('first')) and same(d,{k:np.concatenate([v,l[k]],1) for k,v in e.items()})
    assert all(np.array_equal(g[k],v) for k,v in old('judge').items())
    for j,batch in enumerate(((a,d,g),generate(110498,192))):
        for k,v in zip(FILES,batch):files+=save(f'{k}{j}',**v)
    return files


def fit(i):
    from curriculum1104 import train
    locked();files=[]
    for j in (0,1):files+=save(f'public{i}{j}',**train(i,j==1,tick))
    return files


def simulate(i):
    from curriculum1104 import predict,GROUPS
    out={}
    for j in (0,1):
        p=load(f'public{i}{j}')
        for b in (0,1):
            for k in GROUPS:
                key=f'{b}{j}{k}';out[key],out[key+'idx']=predict(p,load(f'first{b}'),load(f'visits{b}'),k,tick)
    return out


def cold(i):
    locked();assert require(f'fit{i}')['pid']!=os.getpid();return save(f'read{i}',**simulate(i))


def report(i,verify=False):
    from curriculum1104 import predict,GROUPS,measure
    require(f'fit{i}');require(f'read{i}');a=load(f'read{i}');r={}
    if verify:assert same(simulate(i),a)
    for b in (0,1):
        g=load(f'judge{b}');d=load(f'visits{b}');first=load(f'first{b}');v={}
        for j in (0,1):
            p=load(f'public{i}{j}');r['check'+str(j)]=float(p['checks'].max())
            for k in GROUPS:
                key=f'{j}{k}';v[key]=a[str(b)+key];v[key+'ref']=predict(p,first,d,k,tick,g['ids'])[0]
        r[['development','fresh'][b]]=measure(v,g)
    return r


def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']


def audit():
    from curriculum1104 import generate,GROUPS
    locked();require('score');r=data('report.json');assert len(r)==3
    for j,(seed,n) in enumerate(((110200,96),(110498,192))):
        for k,v in zip(FILES,generate(seed,n)):assert same(v,load(f'{k}{j}'))
    for i,row in enumerate(r):assert report(i,True)==row
    emit('audit.json',dict(passed=all(m['fresh']['passed'] for m in r),scores=[{k:[a[0] for a in m['fresh']['stats'][k]['raw']] for k in GROUPS} for m in r]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:fit(i) if mode=='fit' else cold(i))
