import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
P='portable_1102'


def old(k):return previous(P,'prepare',k+'.npz')
def models(i):
    yield 'net'+str(i),previous('response_1085',f'fit{i}',f'public{i}.npz')
    if i==0:yield 'poly',None


def join(a,b):
    import numpy as np
    return {k:np.concatenate([v,b[k]],1) for k,v in a.items()}


def same(a,b):
    import numpy as np
    return a.keys()==b.keys() and all(np.array_equal(v,b[k]) for k,v in a.items())


def prepare():
    from attribution1103 import reveal,material,validate
    h=previous(P,'prepare','lock.json');assert all(h[k]==meter.sha(H/k) for k in ('response1085.py','experience_bank.py','portable1102.py','task.py','access.py'))
    assert previous(P,'audit','audit.json')['passed'] is False
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')})
    for n,d in zip(('first','early','late','judge'),material()):assert same(d,old(n))
    v=reveal();validate(v,old('first'),join(old('early'),old('late')),old('judge'))
    return ['lock.json']+save('hidden',**v)


def simulate(i):
    from attribution1103 import original,interventions,GROUPS
    import numpy as np
    first=old('first');d=join(old('early'),old('late'));h=load('hidden');out={}
    for arm,p in models(i):
        for k in GROUPS:
            u=arm+k;action,route=original(p,first,d,k,tick);ref1=previous(P,f'fit{i}',f'a{u}.npz');ref2=previous(P,f'read{i}',f'b{u}.npz')
            for name,v in [('actions',action),('idx',route)]:assert np.array_equal(v,np.concatenate([ref1[name],ref2[name]],1))
            out[u+'raw']=action;out[u+'identity']=interventions(p,h,first,d,k,'identity',tick)
            if arm=='poly':
                for mode in ('basis','eight','clean','least'):out[k+mode]=interventions(p,h,first,d,k,mode,tick)
    return out


def fit(i):
    locked();return save(f'actions{i}',**simulate(i))


def measure(i):
    from attribution1103 import measure,GROUPS
    require('fit0');require(f'fit{i}');a=load(f'actions{i}');b=load('actions0');h=load('hidden');g=old('judge');r={}
    for arm,p in models(i):
        r[arm]={}
        for k in GROUPS:
            tick();v={name:a[arm+k+name] for name in ('raw','identity')};v.update({name:b[k+name] for name in ('basis','eight','clean','least')})
            r[arm][k]=measure(v,h,g,k)
    return r


def cold(i):
    locked();assert require(f'fit{i}')['pid']!=os.getpid();name=f'stats{i}.json';emit(name,measure(i));return [name]


def score():
    locked();r={}
    for i in range(3):require(f'read{i}');r.update(data(f'stats{i}.json'))
    emit('report.json',r);return ['report.json']


def audit():
    from attribution1103 import reveal
    locked();require('score');r=data('report.json');assert same(reveal(),load('hidden'))
    for i in range(3):
        require(f'read{i}');assert same(simulate(i),load(f'actions{i}'));assert measure(i)==data(f'stats{i}.json')
    assert r['poly']['poly']['feature']==[0.,0.,0.] and all(r[key]==v for j in range(3) for key,v in data(f'stats{j}.json').items())
    emit('audit.json',dict(passed=all(r[f'net{i}']['wave'][key][1]>0 for i in range(3) for key in ('identity','feature')),scores={arm:{k:{name:a[0] for name,a in item['last'].items()} for k,item in group.items()} for arm,group in r.items()}));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:fit(i) if mode=='fit' else cold(i))
