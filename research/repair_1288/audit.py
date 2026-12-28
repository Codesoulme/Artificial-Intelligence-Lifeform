"""Replay the logical history in order without using the repair code."""
from pathlib import Path
import sys
import random
import numpy as np
from train import ROOT,read
from traceback_edits import Journal


def step(edit,bits,state):
    which=edit['base']
    if edit['slot'] is not None and bits[edit['slot']]:
        which=1-which
    value=edit['n']
    if edit['method']=='other':
        value+=state[1-which]
    elif edit['method']=='self':
        value+=state[which]
    return which,value%4


def stress():
    rng=random.Random(1288001)
    tests=0
    longest=0
    for size in (2,8,32):
        for length in (0,1,8,64,512,2048):
            for family in range(3):
                start=[rng.randrange(4),rng.randrange(4)]
                journal=Journal(start)
                script=[]
                for i in range(length):
                    slot=rng.choice([None]+list(range(size)))
                    kind=['set',rng.choice(['set','self','other']),'other'][family]
                    edit=dict(slot=slot,base=rng.randrange(2),method=kind,n=rng.randrange(4))
                    script.append(edit)
                    journal.append(edit)
                for trial in range(16):
                    bits=[rng.randrange(2) for _ in range(size)]
                    expected=list(start)
                    for edit in script:
                        k,v=step(edit,bits,expected)
                        expected[k]=v
                    info=journal.recover(bits)
                    assert info['values']==expected
                    longest=max(longest,len(info['used']))
                    tests+=1
    print('Independent symbolic histories and assignments:',tests,'maximum touched:',longest)
    return tests,longest


def audit(root):
    fit=read(root/'fit.json')
    rows=read(root/'decisions.json.gz')
    report=read(root/'score.json')
    parent=read(ROOT.parent/'transfer_1287/results/fit.json')
    arms=['teach0','affected0','full0','slice0','teach1','affected1','full1','slice1']
    checks={}
    for turn,s in enumerate(['282000','283000']):
        doc=read(root/(s+'.json.gz'))
        assert doc['seed']==int(s) and len(doc['steps'])==34 and doc['arms']==arms
        assert doc['items']==[[19,26,34],[19,25,35],[18,25,35],[16,24,34]]
        assert doc['weights'] and doc['bytes']==131072
        init=[(2+turn)%4,(3+turn)%4]
        bits=[turn,1-turn]
        assert fit[s]['initial']==init and fit[s]['phrases']==parent[s][:8]
        edits=fit[s]['stream']
        assert len(edits)==15
        for idx,e in enumerate(edits):
            q=[0,1,2,3,4,5,2,3,0,5,1,None,4,1,3][idx]
            method=['set']*7+['other','self','other','self','set','other','self','other']
            n=[1,3,2,0,3,1,2,1,2,1,1,0,2,1,3][idx]
            expected_slot=(q%2)^turn if q is not None else None
            base=parent[s][q+2]['options'][0] if q is not None else 1-turn
            assert e==dict(q=q,slot=expected_slot,base=base,method=method[idx],
                           n=(n+(turn if method[idx]=='set' else 0))%4)
        for j,arm in enumerate(arms):
            name=s+'/'+arm
            fault=j//4
            trace=doc['traces'][j]
            assert rows[name]['trace']==trace
            history=[]
            truth=[]
            last=[]
            metrics={key:0 for key in ['storage','ghost','collateral','uncovered','constraints','reverse',
                'feedback','writes','later','disturbed','transient']}
            metrics['used']=None
            for i,d in enumerate(doc['steps']):
                k=v=want=ideal=None
                if i<4:
                    want=k=i
                    ideal=(bits+init)[i]
                    v=ideal^int(i==fault)
                elif i==16:
                    k=fault
                    v=bits[k]
                elif i<16 or i>30:
                    op=edits[i-4 if i<16 else i-19]
                    w,ideal=step(op,bits,truth[2:])
                    want=2+w
                    loc,v=step(op,last[:2],last[2:])
                    k=2+loc
                elif arm.startswith('slice') and i<19:
                    if i==17:
                        assert trace['values']==truth[2:]
                        seen=set()
                        for dest,cutoff,index in trace['links']:
                            assert index not in seen
                            seen.add(index)
                            assert index==max(t for t in range(cutoff) if step(edits[t],bits,init)[0]==dest)
                        required=set()
                        for dst in (0,1):
                            for pos in range(11,-1,-1):
                                op=edits[pos]
                                if step(op,bits,init)[0]!=dst:
                                    continue
                                required.add(pos)
                                if op['method']=='set':
                                    break
                                if op['method']=='other':
                                    dst=1-dst
                        assert sorted(required)==trace['used']==sorted(seen)
                        metrics['used']=len(seen)
                    if truth[i-15]!=last[i-15]:
                        k=i-15
                        v=truth[k]
                elif arm.startswith('full') and i<19:
                    k=i-15
                    v=init[k-2]
                elif i>=19 and (arm.startswith('full') or
                               (arm.startswith('affected') and edits[i-19]['slot']==fault)):
                    loc,v=step(edits[i-19],bits,last[2:])
                    k=loc+2
                assert (d['destinations'][j],d['values'][j])==(k,v)
                if i<4:
                    history.append(v)
                    truth.append(ideal)
                else:
                    if want is not None:
                        truth[want]=ideal
                    if k is not None:
                        history[k]=v
                if i:
                    assert d['before'][j]==doc['steps'][i-1]['after'][j]
                change=d['before'][j]!=d['after'][j]
                evidence=d['stats'][j]
                if k is None:
                    assert not change and evidence is None
                else:
                    assert set(evidence)=={'m2.','m4.'}
                n=len(history)
                r=d['reads'][j]
                got=[max(range(4),key=lambda x:a[x]+b[x]) for a,b in r['score'][:n]]
                lost=[m for m,x in enumerate(last) if m!=k and got[m]!=x]
                low=[m for m in range(n) if np.mean(r['coverage'][m])<=.99]
                bad=sum(z['rank']!=n or max(z['current'],z['spill'])>1e-6 for z in (evidence or {}).values())
                ok=got==r['reverse'][:n] and r['scoreGap']<=1e-6 and r['coverGap']<=1e-6
                assert rows[name]['events'][i]==dict(chosen=k,value=v,want=want,ideal=ideal,
                    target=truth,sim=history,pred=got,low=low,invalid=bad,reversedOK=ok,mutated=change,leakage=lost)
                metrics['storage']+=sum(a!=b for a,b in zip(got,history))
                metrics['collateral']+=len(lost)
                metrics['constraints']+=bad
                metrics['reverse']+=int(not ok)
                metrics['uncovered']+=len(low)
                errors=sum(a!=b for a,b in zip(got[2:],truth[2:]))
                if i>=16:
                    metrics['feedback']+=int(got[:2]!=bits)
                if i==16:
                    metrics['before']=errors
                if 17<=i<=30:
                    metrics['transient']+=errors
                    metrics['writes']+=int(k is not None)
                    metrics['disturbed']+=int(got[3-turn]!=turn)
                if i==30:
                    metrics['after']=errors
                if i>=31:
                    metrics['later']+=errors
                last=got
            assert (trace is not None)==arm.startswith('slice')
            assert metrics==report['groups'][name]
            valid=not sum(metrics[f] for f in ('storage','collateral','constraints','reverse','uncovered','feedback'))
            if j%4>=2:
                valid&=metrics['after']==metrics['later']==0
            if j%4==3:
                valid&=metrics['used']<12 and metrics['writes']==metrics['before'] and not metrics['disturbed']
            checks[name]=valid
        cases=lambda a:[report['groups'][s+'/'+a+str(k)] for k in (0,1)]
        checks[s+'/contrast']=min(sum(r['after'] for r in cases(a)) for a in ('teach','affected'))>0
        checks[s+'/cost']=sum(r['writes'] for r in cases('slice'))<sum(r['writes'] for r in cases('full'))
    assert set(report['groups'])==set(rows)=={s+'/'+a for s in fit for a in arms}
    assert checks==report['checks'] and all(checks.values())==report['keep']
    stress()
    print('Verified source positions, dependencies, actual readouts and repair windows.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
