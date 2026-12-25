"""T1167. Run a fresh experiment on CPU. No online services or checkpoints."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import argparse
import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from policy import classify,move,decide,scalar,tick

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PREV=HERE.parent/'twins_1166/run.py'
spec=importlib.util.spec_from_file_location('twins',PREV)
twins=importlib.util.module_from_spec(spec)
spec.loader.exec_module(twins)
METHODS=('random','split','uncertain','trained','scalar_random','scalar_split')
BRANCHES=('keep','flip','unanimous')
FIELDS=('all','early','last9','damage','late_damage','split_queries','received','first_evidence','end')


def guard():
    twins.old.guard()
    for d in [HERE,HERE.parent,ROOT,Path.cwd()]:
        if (d/'STOP').exists():raise RuntimeError('STOP')


def write(dest,obj):
    with dest.open('xb') as f:
        f.write(twins.old.encode(obj)+b'\n')


def scenario(seed,minority):
    init,votes,q,bad,steady,flip=twins.make(seed,minority)
    unanimous=steady.copy()
    unanimous[12:]^=votes[12:].min(2)==votes[12:].max(2)
    return init.tolist(),votes.tolist(),q.tolist(),[a.tolist() for a in (steady,flip,unanimous)]


def fit():
    counts=np.zeros((2,4,3),int)
    sums=np.zeros_like(counts)
    for seed in range(61000,61512):
        if seed%32==0:guard()
        _,v,q,ys=scenario(seed,bool(seed%2))
        # Reduce immediately to random probe results. Train without unqueried answers.
        data=[]
        for t,j in enumerate(q):
            c,m=classify(v[t])[j]
            data.append((c,int(m==ys[(seed//2)%2][t][j])))
        levels=[2,2]
        for t in range(18):
            if t>=3:
                c,r=data[t-3]
                levels[c]=move(levels[c],r)
            kind=data[t][0]
            pending=sum(k==kind for k,_ in data[max(0,t-2):t])
            key=kind,levels[kind],pending
            gain=0
            # At t+3 this measurement arrives. Use only the four later random probes.
            for skip in (False,True):
                temp=levels.copy()
                for u in range(t+1,t+7):
                    j=u-3
                    if j>=0 and not (skip and j==t):
                        c,r=data[j]
                        temp[c]=move(temp[c],r)
                    if u>=t+3:
                        c,r=data[u]
                        gain+=(1 if skip else -1)*int((temp[c]>=2)!=r)
            counts[key]+=1
            sums[key]+=gain
    assert counts.sum()==512*18
    return dict(counts=counts.tolist(),gains=sums.tolist(),values=(sums/(counts+8)).tolist())


def packet(t,rows,truth,votes,first):
    feedback=None
    if t>=3:
        j=rows[t-3]['q']
        feedback=[t-3,j,truth[t-3][j]]
    return dict(feedback=feedback,votes=votes[t],first=first[t])


def simulate(method,values,votes,first,truth):
    rows=[]
    pending=[]
    levels=[2,2]
    theta=0.
    for t in range(24):
        msg=packet(t,rows,truth,votes,first)
        if method.startswith('scalar_'):
            if t>=3:
                when,j,c,m=pending.pop(0)
                assert msg['feedback'][:2]==[when,j]
                if c:theta=scalar(theta,m==msg['feedback'][2])
            levels=[2,1 if theta<0 else 2]
            pred,q,(c,m)=decide(levels,pending,msg['votes'],msg['first'],method[7:],values)
            pending.append([t,q,c,m])
            row=dict(t=t,levels=levels,pred=pred,q=q,theta=theta,pending=pending.copy())
        else:
            row=tick(levels,pending,t,msg['feedback'],msg['votes'],msg['first'],method,values,
                     levels.copy,levels.__setitem__)
        rows.append(row)
    return rows


def measure(initial,truth,steady,rows):
    error=early=last=damage=late=split=0
    first=24
    prev=actual=initial
    for t,row in enumerate(rows):
        j=row['q']
        split+=row['pending'][-1][2]
        if truth[t][j]!=steady[t][j]:first=min(first,t+3)
        wrong=[a!=b for a,b in zip(row['pred'],truth[t])]
        error+=sum(wrong)
        early+=sum(wrong)*int(12<=t<15)
        last+=sum(wrong)*int(t>=15)
        hurt=sum(wrong[i] and prev[i]==actual[i]==truth[t][i] for i in range(4))
        damage+=hurt
        late+=hurt*int(t>=12)
        prev,actual=row['pred'],truth[t]
    return [error,early,last,damage,late,split,len(rows)-len(rows[-1]['pending']),first,sum(wrong)]


def core_demo(seed,values,world,expected):
    _,votes,first,ys=world
    rows=[]
    phases=[]
    for start in (0,12):
        guard()
        args=dict(seed=seed,values=values,start=start)
        if start:args['snap']=phases[0]['trace'][-1]['snap']
        with subprocess.Popen([sys.executable,'-B',str(HERE/'worker.py')],stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,text=True,encoding='utf8') as proc:
            def exchange(packet):
                proc.stdin.write(json.dumps(packet)+'\n')
                proc.stdin.flush()
                line=proc.stdout.readline()
                if not line:raise RuntimeError('worker closed')
                return json.loads(line)
            try:
                opening=exchange(args)
                assert proc.pid in (opening['pid'],opening['ppid'])
                if start:
                    assert opening['pid']!=phases[0]['opening']['pid']
                    assert opening['snap']==args['snap'] and opening['levels']==rows[-1]['levels']
                trace=[]
                for t in range(start,start+12):
                    guard()
                    msg=packet(t,rows,ys[1],votes,first)
                    got=exchange(msg)
                    rows.append(got['row'])
                    trace.append(dict(packet=msg,**got))
                proc.stdin.close()
                assert proc.wait(timeout=10)==0
            finally:
                if proc.poll() is None:proc.kill()
            phases.append(dict(launcher=proc.pid,opening=opening,trace=trace,exit=proc.returncode))
    return dict(seed=seed,phases=phases,step_mismatches=sum(x!=y for x,y in zip(rows,expected,strict=True)),
                score=measure(world[0],ys[1],ys[0],rows))


def main(dest,pilot):
    guard()
    dest.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    table=fit()
    train_seconds=time.perf_counter()-start
    seeds=[116700] if pilot else list(range(116701,116797))
    scores={}
    with (dest/'events.jsonl.gz').open('xb') as stream,gzip.GzipFile(filename='',fileobj=stream,mode='wb',mtime=0) as f:
        for seed in seeds:
            guard()
            for direction in ('majority','minority'):
                world=scenario(seed,direction=='minority')
                init,votes,first,ys=world
                for method in METHODS:
                    runs=[]
                    for branch,y in zip(BRANCHES,ys):
                        rows=simulate(method,table['values'],votes,first,y)
                        score=measure(init,y,ys[0],rows)
                        assert score[6]==21
                        if runs:assert rows[:score[7]]==runs[0][:score[7]]
                        scores.setdefault('/'.join((direction,branch,method)),[]).append(score)
                        runs.append(rows)
                    if seed==seeds[0] and direction=='majority' and method=='trained':
                        demo=core_demo(seed,table['values'],world,runs[1])
                        write(dest/'core.json',demo)
                    f.write(twins.old.encode([seed,direction,method,world,runs])+b'\n')
    totals={k:np.sum(v,axis=0).tolist() for k,v in scores.items()}
    samples=np.random.default_rng(1167).integers(len(seeds),size=(5000,len(seeds)))
    tests={}
    passed=True
    for d in ('majority','minority'):
        for other in ('random','split'):
            key=d+'/flip/'
            delta=np.array(scores[key+'trained'])[:,2]-np.array(scores[key+other])[:,2]
            ci=np.quantile(delta[samples].mean(1),[.025,.975]).tolist()
            tests[d+'/'+other]=dict(delta=int(delta.sum()),ci=ci,wins=int((delta<0).sum()),ties=int((delta==0).sum()))
            passed &= bool(delta.sum()<0 and ci[1]<0)
        for br,field in [('keep',2),('unanimous',2),('flip',4)]:
            k=f'{d}/{br}/'
            passed &= totals[k+'trained'][field]<=totals[k+'random'][field]
    files=[HERE/p for p in ['PLAN.md','policy.py','run.py','worker.py','audit.py']]+[PREV,twins.prev.HERE/'run.py',twins.old.HERE/'run.py']
    files.extend(p for p in twins.old.CORE.glob('*.py') if p.name!='stage.py')
    write(dest/'report.json',dict(seeds=seeds,table=table,scores=scores,totals=totals,columns=FIELDS,tests=tests,
        passed=passed if not pilot else None,train_seconds=train_seconds,seconds=time.perf_counter()-start,
        python=sys.version.split()[0],numpy=np.__version__,sources={p.relative_to(ROOT).as_posix():twins.prev.sha(p) for p in files}))
    print('seeds',len(seeds),'core step differences',demo['step_mismatches'],'criterion',passed if not pilot else 'pilot')


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args=cli.parse_args()
    main(args.dest,args.pilot)
