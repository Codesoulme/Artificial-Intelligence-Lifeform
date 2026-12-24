import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *
O='consolidation_1024';P='probe_1025';M='align_1026'


def prepare():
    h=previous('retrieve_1107','prepare','lock.json');assert all(meter.sha(H/k)==h[k] for k in ('solver.py','access.py','task.py','train.py','regression.py','transfer1106.py'))
    assert meter.sha(H/'margin.py')==previous(M,'prepare','lock.json')['margin.py']
    assert len(previous('stream_1109','audit','audit.json')['scores'])==3
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']


def network(i):
    corelib();import solver,slow197,spora189,fast190
    fast190.enable();assert Path(solver.__file__).resolve()==H/'solver.py'
    return (*solver.core.model(i),slow197,spora189)


def questions(i):return previous(P,f'fit{i}',f'input{i}.npz')['q'][0]
def labels():return previous(P,'prepare','labels.npz')['y']


def fit(i):
    import numpy as np
    from condition1110 import collect,fit as train,evaluate
    locked();p,mask,_,slow,net=network(i);prior=previous(O,f'fit{i}',f'fit{i}.npz');old=collect(p,prior['q'],net,tick)
    w0=np.concatenate([p[f'm4.P{j}a'] for j in range(2)],axis=1).astype(float)
    learned=train(old,w0,111000+i,tick);q=questions(i)
    def names(u):return set(map(tuple,u[mask[u]].reshape(-1,3)[:,1:]))
    assert not names(prior['q'])&names(q)
    data=collect(p,q,net,tick);result=evaluate(p,learned,old,data,labels(),tick)
    np.testing.assert_allclose(result['old'][0],prior['b'].reshape(-1,4),atol=1e-5)
    return save(f'fit{i}',**learned,inputs=old)+save(f'delta{i}',**result)


def cold(i):
    from transfer1106 import actual
    from condition1110 import ARMS
    locked();assert require(f'fit{i}')['pid']!=os.getpid();p,_,_,slow,net=network(i);q=questions(i);d=load(f'delta{i}');out={}
    for k,w in zip(ARMS,load(f'fit{i}')['weights']):
        params=p.copy()
        for j in range(2):params[f'm4.P{j}a']=w[:,16*j:16*(j+1)].copy()
        out[k]=actual(params,slow,net,q,d[k],False,tick)
    return save(f'read{i}',**out)


def report(i,verify=False):
    import numpy as np
    from condition1110 import fit as train,stats
    for k in (f'fit{i}',f'read{i}'):require(k)
    m=load(f'fit{i}');d=load(f'delta{i}');z=load(f'read{i}')
    if verify:
        check=train(m['inputs'],m['weights'][0].astype(float),111000+i,tick)
        for k,v in check.items():np.testing.assert_allclose(v,m[k],atol=1e-9)
        old=previous(M,f'fit{i}',f'fit{i}.npz')
        for k,u in [('basex','X'),('baseb','b')]:np.testing.assert_allclose(d[k],old[u],atol=1.e-5)
    return stats(m,d,z,labels())


def score():
    locked();emit('report.json',[report(i) for i in range(3)]);return ['report.json']


def audit():
    locked();require('score');r=data('report.json');assert len(r)==3
    for i,row in enumerate(r):assert row==report(i,True)
    emit('audit.json',dict(passed=all(m['passed'] for m in r),scores=[m['results'] for m in r]));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
