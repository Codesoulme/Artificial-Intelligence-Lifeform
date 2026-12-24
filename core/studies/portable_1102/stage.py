import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
P='capacity_1101';FILES=('first','early','late','judge');ZIP='spora_control_1102.zip'


def arms(i):return ['net0','poly'] if i==0 else [f'net{i}']
def public(i):
    w=previous('response_1085',f'fit{i}',f'public{i}.npz');return {k:v for k,v in w.items() if k.startswith('learned')}


def prepare():
    from portable1102 import material
    import numpy as np,zipfile,io
    h=previous(P,'prepare','lock.json');assert all(h[k]==meter.sha(H/k) for k in ('response1085.py','experience_bank.py','task.py','access.py'))
    assert previous(P,'audit','audit.json')['passed']['independent']
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});files=['lock.json',ZIP]
    with zipfile.ZipFile(D/ZIP,'x') as z:
        z.write(H/'learner.py','spora_control/__init__.py');z.write(H/'experience_bank.py','spora_control/experience_bank.py');z.write(H/'USAGE.md','USAGE.md')
        for i in range(3):
            buf=io.BytesIO();np.savez(buf,**public(i));z.writestr(f'spora_control/net{i}.npz',buf.getvalue())
    for name,v in zip(FILES,material()):files+=save(name,**v)
    return files


def package():
    sys.path.insert(0,str(D/ZIP));import spora_control
    assert Path(spora_control.__loader__.archive)==D/ZIP and Path(spora_control.experience_bank.__loader__.archive)==D/ZIP
    return spora_control.Learner


def process(i,late):
    locked();L=package()
    from portable1102 import run_persons,GROUPS
    files=[]
    if late:assert require(f'fit{i}')['pid']!=os.getpid()
    else:first=load('first')
    d=load('late' if late else 'early')
    for arm in arms(i):
        for k in GROUPS:
            u=arm+k;params=dict(saved=load('a'+u)) if late else dict(first=first)
            a=run_persons(L,arm,k,d,tick,**params);files+=save(('b' if late else 'a')+u,**a)
    return files


def report():
    import numpy as np
    from portable1102 import stats,GROUPS,verify,negative
    L=package();first=load('first');g=load('judge');a=load('early');b=load('late');d={k:np.concatenate([v,b[k]],1) for k,v in a.items()};scores={};worst=0.;reject=0;sizes={}
    for i in range(3):
        require(f'fit{i}');require(f'read{i}')
        for arm in arms(i):
            reject+=negative(L,arm,first);scores[arm]={};p=public(i) if arm!='poly' else None
            for k in GROUPS:
                u=arm+k;early=load('a'+u);late=load('b'+u);sizes[arm]=early['blobs'].shape[1]
                worst=max(worst,verify(p,k,first,d,early,late,tick))
                actions=np.concatenate([early['start'][:,None],early['actions'],late['actions']],1);scores[arm][k]=(actions==g[k]).mean(-1)
    return dict(arms=stats(scores),max_error=worst,rejected=reject,sizes=sizes,archive_size=(D/ZIP).stat().st_size,digest=meter.sha(D/ZIP))


def score():
    locked();emit('report.json',report());return ['report.json']


def audit():
    from portable1102 import material,GROUPS
    import numpy as np,zipfile,io
    locked();require('score');r=data('report.json');assert report()==r
    for k,v in zip(FILES,material()):assert all(np.array_equal(w,load(k)[key]) for key,w in v.items())
    with zipfile.ZipFile(D/ZIP) as z:
        assert len(z.namelist())==6 and z.testzip() is None
        for k,q in [('learner.py','spora_control/__init__.py'),('experience_bank.py','spora_control/experience_bank.py'),('USAGE.md','USAGE.md')]:assert (H/k).read_bytes()==z.read(q)
        for i in range(3):
            with np.load(io.BytesIO(z.read(f'spora_control/net{i}.npz')),allow_pickle=False) as v:
                w=public(i);assert w.keys()==set(v.files) and all(np.array_equal(v[k],a) for k,a in w.items())
    emit('audit.json',dict(package_verified=True,passed=all(r['arms'][f'net{i}']['passed'] for i in range(3)),scores={arm:[v[k]['last'][0] for k in GROUPS] for arm,v in r['arms'].items()}));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:process(i,mode=='read'))
