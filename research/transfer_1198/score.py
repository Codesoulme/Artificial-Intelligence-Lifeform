"""Post-hoc scoring. No model dependencies or adaptation code."""
import argparse
import json
import gzip
from pathlib import Path
import numpy as np

STEPS=(0,1,2,4,5,8)
MODES=('frozen','fast','inplace','joint','off','sgd','table')


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def evaluate(folder,batch):
    data=[load(folder/f'b{batch}s{i}/trace.json.gz') for i in range(2)]
    assert all(data[0][k]==data[1][k] for k in data[0] if k!='cases')
    cases=data[0]['cases']+data[1]['cases']
    worlds=[c['world'] for c in cases]
    assert [w['seed'] for w in worlds]==list(range(276100+batch*1000,276116+batch*1000))
    assert all(worlds[i]['perm']==worlds[i+1]['perm'] and [worlds[i]['axis'],worlds[i+1]['axis']]==[0,1] for i in range(0,16,2))
    assert len({tuple(w['perm']) for w in worlds})==8
    for w in worlds:
        assert not set(map(tuple,w['teach']))&set(map(tuple,w['test']))
        assert w['labels']+w['feedback']==[w['perm'][q[w['axis']]%8] for q in w['test']+w['teach']]
    known=np.array([w['possibilities'] for w in worlds])==1
    assert known[:,-1].all()
    target=np.array([w['labels'] for w in worlds])[:,None,:]
    all_scores={};summary={}
    for mode in MODES:
        trajectories=[case['results'][mode] for case in cases]
        def answers(field):
            arr=np.array([[f[field] for f in r['snapshots']] for r in trajectories])
            assert np.isfinite(arr).all()
            return arr if mode=='table' else arr.argmax(-1)
        correct=answers('new')==target
        old=answers('old')==np.tile(np.arange(4),4)
        damaged=old[:,0:1,:]&~old
        by_case=correct.mean(-1)
        all_scores[mode]=by_case
        assert all([f['n'] for f in r['snapshots']]==list(STEPS) for r in trajectories)
        hit=[next((n for n,s in zip(STEPS,row) if s>=.75),None) for row in by_case]
        assert len({r['bytes'] for r in trajectories})==1
        def counts(v):return v.sum((0,2)).tolist()
        summary[mode]=dict(bytes=trajectories[0]['bytes'],correct=counts(correct),old=counts(old),damage=counts(damaged),
            knownRight=counts(known&correct),knownWrong=counts(known&~correct),unknownRight=counts(~known&correct),
            unknownWrong=counts(~known&~correct),first=hit,perCase=by_case.tolist(),
            axis=[int(correct[i::2,-1].sum()) for i in (0,1)])
    assert np.array_equal(all_scores['fast'],all_scores['off'])
    ix=np.random.default_rng(1198+batch).integers(8,size=(5000,8));contrasts={}
    for a,b in [('joint','off'),('joint','inplace'),('joint','sgd'),('joint','table'),('inplace','frozen'),('fast','frozen')]:
        d=(all_scores[a]-all_scores[b]).reshape(8,2,6).mean(1)
        ci=np.quantile(d[ix].mean(1),[.025,.975],axis=0)
        contrasts[a+'-'+b]=dict(mean=d.mean(0).tolist(),low=ci[0].tolist(),high=ci[1].tolist(),clusters=d[:,-1].tolist())
    s=summary['joint'];effect=contrasts['joint-off']
    checks=dict(oldReady=s['old'][0]>=240,retention=max(s['damage'])<=.05*256,
                switch=effect['mean'][-1]>=.05 and effect['low'][-1]>0,
                absolute=s['correct'][-1]>=.6*128,vsSingle=contrasts['joint-inplace']['mean'][-1]>=0,
                vsSGD=contrasts['joint-sgd']['mean'][-1]>=0)
    return dict(batch=batch,checks=checks,passed=all(checks.values()),initial=data[0]['initial'],
                known=counts(known),perms=[w['perm'] for w in worlds[::2]],summary=summary,contrasts=contrasts)


def score(folder):
    batches=[evaluate(folder,b) for b in (0,1)]
    assert batches[0]['initial']!=batches[1]['initial']
    assert not any(p in batches[1]['perms'] for p in batches[0]['perms'])
    return batches


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser();cli.add_argument('folder',type=Path);args=cli.parse_args()
    print(json.dumps(score(args.folder),indent=2,allow_nan=False))
