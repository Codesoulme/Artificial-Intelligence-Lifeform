import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *

CASES=('portable','portable_bad','trained','trained_bad')

def prepare():
    assert previous('journey_1128','audit','audit.json')['replayed']==15
    src=previous('journey_1128','prepare','lock.json')
    for k in ('person.py','kernels.py','tape189.py','spora189.py','fast190.py','slow197.py'):
        assert meter.sha(H/k)==src[k]
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')})
    return ['lock.json']

def models(i):
    from person import public_seed
    from preserve1111 import replace
    corelib()
    import solver
    assert Path(solver.__file__).resolve()==H/'solver.py'
    p,_,_=solver.core.model(i)
    m=previous('preserve_1111',f'fit{i}',f'fit{i}.npz')
    trained=replace(p,m['w'][1],m['right'][2])
    return {k:(public_seed if k.startswith('portable') else lambda seed:trained) for k in CASES}

def execute(i,cold):
    locked()
    from journey import segment,snapshot,world
    if cold:assert require(f'fit{i}')['pid']!=os.getpid()
    factories=models(i);files=[]
    for k in CASES:
        noisy=k.endswith('bad');seed=112800+i
        saved=data(f'{k}_snapshot{i}.json') if cold else None
        result=segment(seed,saved,factories[k],noisy,tick)
        entries={'after':result} if cold else {'before':result,'world':world(seed,noisy),'snapshot':snapshot(result)}
        for name,obj in entries.items():
            path=f'{k}_{name}{i}.json';emit(path,obj);files.append(path)
    return files

def report(i,verify=False):
    from demo import check,score,world,snapshot
    for phase in ('fit','read'):require(f'{phase}{i}')
    factories=models(i) if verify else None
    result={};traces={}
    for k in CASES:
        tick();noisy=k.endswith('bad')
        a,b=data(f'{k}_before{i}.json'),data(f'{k}_after{i}.json')
        assert snapshot(a)==data(f'{k}_snapshot{i}.json') and world(112800+i,noisy)==data(f'{k}_world{i}.json')
        assert a['pid']==require(f'fit{i}')['pid'] and b['pid']==require(f'read{i}')['pid']
        result[k]=check(a,b,factories[k],noisy) if verify else score(a,b,noisy)
        traces[k]={arm:row['trace']+b['rows'][arm]['trace'] for arm,row in a['rows'].items()}
    for name in ('portable','trained'):
        for arm,t in traces[name].items():assert t[:3]==traces[name+'_bad'][arm][:3]
    for suf in ('','_bad'):
        for arm in ('table','gate_table','online'):assert traces['portable'+suf][arm]==traces['trained'+suf][arm]
        assert traces['portable'+suf]['core'][0]['state']['backbone']!=traces['trained'+suf]['core'][0]['state']['backbone']
    return result

def scoring():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']

def audit():
    locked();require('score')
    from journey import passed
    results=data('report.json');assert len(results)==3
    for i,r in enumerate(results):assert r==report(i,True)
    conditions={k:[passed(r[k]) for r in results] for k in CASES}
    emit('audit.json',dict(passed=all(all(v) for v in conditions.values()),cases=conditions,replayed=60,corrupt_rejected=60,blind_equal=60))
    return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=scoring,audit=audit)[mode])
else:run(mode+str(i),lambda:execute(i,mode=='read'))
