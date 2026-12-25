"""Reconstruct the choices without importing the policy or using the world generator."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import gzip
import json
import math
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CORE=ROOT/'core/journey'
if not CORE.is_dir():CORE=ROOT/'github_core/core/journey'
sys.path.insert(0,str(CORE))
from person import Backbone,Person,digest,public_seed


def recount(world,truth,method,rows,values):
    init,votes,order,keys=world
    levels=[2,2]
    theta=0.
    issued=[]
    pending=[]
    prev=prior=init
    wrong=[]
    losses=[]
    first=24
    assert len(truth)==len(rows)==len(votes)==len(order)==24
    for t,r in enumerate(rows):
        if t>=3:
            when,j,kind,majority=pending.pop(0)
            assert when==t-3
            correct=truth[when][j]==majority
            if method.startswith('scalar'):
                if kind:theta+=2*(int(correct)-1/(1+math.exp(-theta)))
                assert abs(theta-r['theta'])<1e-10
                levels[1]=1 if theta<0 else 2
            else:
                levels[kind]=min(3,max(0,levels[kind]+2*int(correct)-1))
        assert r['levels']==levels and r['t']==t
        candidates=[]
        expected=[]
        assert len(votes[t])==4 and len(r['pred'])==4
        for i,v in enumerate(votes[t]):
            c=int(len(set(v))>1)
            m=sorted(v)[1]
            expected.append(m if levels[c]>1 else 1-m)
            count=sum(x[2]==c for x in pending)
            weight=values[c][levels[c]][count] if method=='trained' else (
                   int(levels[c] in (1,2)) if method=='uncertain' else c if method.endswith('split') else 0)
            candidates.append((weight,-((i-order[t])%4),i,c,m))
        _,_,i,c,m=max(candidates)
        pending.append([t,i,c,m])
        issued.append(c)
        assert r['q']==i and r['pending']==pending and r['pred']==expected
        if truth[t][i]!=keys[0][t][i]:first=min(first,t+3)
        wrong.append(sum(x!=y for x,y in zip(truth[t],expected,strict=True)))
        losses.append(sum(x==y==z!=a for x,y,z,a in zip(prior,prev,truth[t],expected,strict=True)))
        prev,prior=expected,truth[t]
    return [sum(wrong),sum(wrong[12:15]),sum(wrong[15:]),sum(losses),sum(losses[12:]),sum(issued),
            len(rows)-len(pending),first,wrong[-1]]


def check_core(demo,world,expected,values):
    seed=demo['seed']
    base=Backbone(public_seed(seed))
    left,right=demo['phases']
    assert left['opening']['pid']!=right['opening']['pid']
    assert left['trace'][-1]['snap']==right['opening']['snap']
    assert len(right['opening']['snap']['data']['pending'])==3
    histories=[]
    keys=[15,37,72,79,88,93]
    def read(snap,step):
        d=snap['data']
        assert set(d)=={'person','person_sha','step','pending','policy_sha'}
        assert snap['sha']==digest(d) and d['step']==step and d['policy_sha']==digest(values)
        p=Person.restore(d['person'],d['person_sha'],'core',seed,base)
        answers=p.directions(keys).tolist()
        assert answers[2:]==[2,3,2,3]
        return p,answers[:2]
    for phase in (left,right):
        opening=phase['opening']
        assert phase['launcher'] in (opening['pid'],opening['ppid']) and phase['exit']==0
        p,levels=read(opening['snap'],len(histories))
        assert levels==opening['levels'] and len(phase['trace'])==12
        assert levels==([2,2] if not histories else histories[-1]['levels'])
        for step in phase['trace']:
            t=len(histories)
            msg=step['packet']
            assert msg['votes']==world[1][t] and msg['first']==world[2][t]
            if t>=3:
                addr=histories[t-3]['q']
                assert msg['feedback']==[t-3,addr,world[3][1][t-3][addr]]
            else:assert msg['feedback'] is None
            prior=p.places.copy()
            p,levels=read(step['snap'],t+1)
            assert levels==step['row']['levels'] and step['snap']['data']['pending']==step['row']['pending']
            changed=(prior!=p.places).any(axis=1).nonzero()[0].tolist()
            assert changed==step['changed']
            if changed:assert t>=3 and changed==[keys[histories[t-3]['pending'][-1][2]]]
            histories.append(step['row'])
    assert demo['score']==recount(world,world[3][1],'trained',histories,values)
    assert demo['step_mismatches']==sum(a!=b for a,b in zip(histories,expected,strict=True))
    probe=left['trace'][-1]['probe']
    p=Person.restore(probe['clone'],digest(probe['clone']),'core',seed,base)
    altered=p.directions(keys).tolist()
    old=histories[11]['levels']
    assert altered==[old[0],3-old[1],2,3,2,3]
    for (answer,q),levels in zip(probe['results'],[old,altered[:2]],strict=True):
        assert answer==[sorted(v)[1]^int(levels[int(len(set(v))>1)]<2) for v in probe['votes']]


def main(dest):
    report=json.loads((dest/'report.json').read_bytes())
    demo=json.loads((dest/'core.json').read_bytes())
    seeds=report['seeds']
    assert seeds in ([116700],list(range(116701,116797))) and demo['seed']==seeds[0]
    table=report['table']
    assert sum(n for c in table['counts'] for l in c for n in l)==9216
    for k in range(2):
        for l in range(4):
            for j in range(3):
                assert table['values'][k][l][j]==table['gains'][k][l][j]/(8+table['counts'][k][l][j])
    methods=['random','split','uncertain','trained','scalar_random','scalar_split']
    waiting={(s,d,m) for s in seeds for d in ('majority','minority') for m in methods}
    totals={}
    paired={}
    with gzip.open(dest/'events.jsonl.gz','rt') as stream:
        for line in stream:
            s,d,m,world,runs=json.loads(line)
            waiting.remove((s,d,m))
            assert paired.setdefault((s,d),world)==world
            assert paired[(s,'majority')][:3]==world[:3]
            a,b,c=world[3]
            for t,ballots in enumerate(world[1]):
                for j,v in enumerate(ballots):
                    assert (a[t][j]!=b[t][j])==(t>=12 and len(set(v))>1)
                    assert (a[t][j]!=c[t][j])==(t>=12 and len(set(v))==1)
            for branch,y,rows in zip(('keep','flip','unanimous'),world[3],runs,strict=True):
                stats=recount(world,y,m,rows,table['values'])
                key=f'{d}/{branch}/{m}'
                assert stats==report['scores'][key][seeds.index(s)]
                assert rows[:stats[7]]==runs[0][:stats[7]]
                totals[key]=[v+w for v,w in zip(totals.get(key,[0]*9),stats,strict=True)]
            if s==seeds[0] and d=='majority' and m=='trained':check_core(demo,world,runs[1],table['values'])
    assert not waiting and totals==report['totals']
    print('audited',len(seeds)*36,'traces plus live Core restore, intervention and pending feedback')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    main(Path(sys.argv[1]))
