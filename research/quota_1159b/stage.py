import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from access import *


def prepare():
    assert not previous('timing_1158','audit','audit.json')['passed']
    h=previous('timing_1158','prepare','lock.json')
    for p in H.glob('*.py'):
        if p.name not in ('guard.py','quota1159.py','stage.py'):assert meter.sha(p)==h[p.name]
    emit('lock.json',{p.name:meter.sha(p) for p in H.iterdir() if p.suffix in ('.md','.py','.ps1')});return ['lock.json']


def report(i,check=False):
    import numpy as np
    from quota1159 import evaluate
    w=previous('context_1148',f'fit{i}',f'weights{i}.json')['context']
    personal=previous('latent_1156',f'fit{i}',f'weights{i}.json')
    policies=previous('timing_1158',f'fit{i}',f'weights{i}.json')
    return evaluate(i,{k:np.asarray(x) for k,x in w.items()},personal,policies,tick,check)


def fit(i):
    locked();row,params=report(i);emit(f'fit{i}.json',row);emit(f'weights{i}.json',params)
    return [f'fit{i}.json',f'weights{i}.json']


def cold(i):
    locked();assert require(f'fit{i}')['pid']!=os.getpid()
    row,params=report(i,True);assert row==data(f'fit{i}.json') and params==data(f'weights{i}.json')
    emit(f'read{i}.json',dict(replay=True,metrics=True,small=True,quota=True));return [f'read{i}.json']


def score():
    locked()
    for i in range(3):require(f'read{i}');require(f'fit{i}')
    emit('report.json',[data(f'fit{i}.json') for i in range(3)]);return ['report.json']


def audit():
    locked();require('score');rows=data('report.json');assert len(rows)==3
    for i,row in enumerate(rows):
        rr,p=report(i);assert row==rr and p==data(f'weights{i}.json')
    groups=[g for row in rows for g in row['groups'].values()];assert len(groups)==6
    for g in groups:
        assert len(g['cases'])==2 and all(len(c)==4 for c in g['cases'].values())
        for c in sum(g['cases'].values(),[]):
            assert len({(v['visible'],v['refresh'],v['calls']) for v in c.values()})==1
            for v in c.values():assert v['errors']==v['damage_time']+v['initial_time']+v['waiting'] and v['correct']==round(v['current']*4608)
    emit('audit.json',dict(passed=all(r['passed'] for r in rows),gain=sum(g['gain'] for g in groups),robust=sum(g['robust'] for g in groups),absolute=sum(sum(g['absolute']) for g in groups),stable=sum(g['stable'] for g in groups),joint=sum(g['passed'] for g in groups)));return ['audit.json']

mode=sys.argv[1];i=int(sys.argv[2]) if len(sys.argv)>2 else None
if i is None:run(mode,dict(prepare=prepare,score=score,audit=audit)[mode])
else:run(mode+str(i),lambda:cold(i) if mode=='read' else fit(i))
