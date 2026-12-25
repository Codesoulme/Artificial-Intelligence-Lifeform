"""Post-hoc search over all history symbols and gate settings. Never used by training."""
import gzip
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('checks1175',HERE/'audit.py')
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
import run1175 as run
import numpy as np


def domain(fit):
    # For the scalar check cache only same-side features. The other side is masked by own.
    p = checks.old.scorer(fit['net'])
    counts = np.zeros((9,8),int)
    peak = [0.]*8
    for length in range(9):
        run.guard()
        for mem in itertools.product(range(4),repeat=length):
            for c in (0,1):
                x = list(checks.old.vector(mem,c))
                if not x[1]:
                    continue
                cross = x[5]*x[6]<0
                x[5:9] = x[13:17] = [0]*4
                prob = p('own',tuple(x))
                if (prob>=.5)==(x[1]>0):
                    continue
                b = int(x[1]*x[2]>0)+2*int(cross)+4*int(abs(prob-.5)>=.25)
                counts[length,b] += 1
                peak[b] = max(peak[b],abs(prob-.5))
    return dict(pairs=2*sum(4**i for i in range(9)),by_length=counts.tolist(),counts=counts.sum(0).tolist(),peak=peak)


def search(dest):
    r = json.loads((dest/'report.json').read_bytes())
    fit = r['fit']
    histories = domain(fit)
    assert all(not any(fit[m]['gate']) for m in ('logged','dense'))
    n = len(r['seeds'])
    cases = {}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        ws = [json.loads(next(f)) for _ in range(n)]
        for line in f:
            arm,policy,s,q,ans,detail = json.loads(line)
            assert detail['logged']==detail['dense']==detail['own']
            cases.setdefault((arm,policy),[]).append((q,ans))
    out,example = {},None
    for policy in run.ROUTES:
        run.guard()
        baseline = np.zeros(5,int)
        diffs = np.zeros((8,5),int)
        support = np.zeros(8,int)
        for arm in run.old.ARMS:
            _,k,m,y,_,_,cut = run.env.ledger(ws,'alternate',[arm]*n)
            q,ans = map(np.array,zip(*cases[arm,policy]))
            sel = np.take_along_axis(k,q[...,None],axis=2)[...,0]
            logs = run.env.records(sel,np.pad(ans,((0,0),(0,3))))
            inputs = logs.reshape(-1,8)
            raw = run.env.features(np.repeat(inputs,2,axis=0),np.tile([0,1],len(inputs)))
            prob = run.env.predict(raw,fit['net'],'own')
            fast = np.where(raw[:,1]==0,prob>=.5,raw[:,1]>0)
            cell = 4*(abs(prob-.5)>=.25)+2*(raw[:,5]*raw[:,6]<0)+(raw[:,1]*raw[:,2]>0)
            def expand(z):
                return np.take_along_axis(z.reshape(n,32,2),k,axis=2)
            base = expand(prob>=.5)!=(m==y)
            delta = (expand(fast)!=(m==y)).astype(int)-base
            groups = expand(cell)
            support += np.bincount(groups[delta!=0],minlength=8)
            age = np.arange(32)[None,:,None]-cut[:,None,None]-{'noise':3,'return':5}.get(arm,0)
            window = (age>=0)&(age<8)
            masks = [window&(age>=3)&(arm in run.old.ARMS[2:]),np.full_like(window,arm=='keep'),
                     window&(arm=='noise'),window&(arm=='split')&(k==0),window&(arm=='unanimous')&(k==1)]
            for j,where in enumerate(masks):
                mask = np.broadcast_to(where,k.shape)
                baseline[j] += base[mask].sum()
                for b in range(8):
                    diffs[b,j] += delta[mask&(groups==b)].sum()
            if policy==fit['logged']['route'] and arm=='return':
                for i,w in enumerate(ws):
                    affected = sel[i,w['cut']+5:w['cut']+10]
                    if len(set(affected))==1:
                        example = dict(seed=w['seed'],cut=w['cut'],start=w['cut']+5,selected=affected.tolist(),
                                       types=k[i,w['cut']+5:w['cut']+10].tolist(),missed=1-int(affected[0]))
                        break
        assert baseline.tolist()==[r['primary'][policy+'/own']]+[r['totals'][b+'/'+policy+'/own'][i] for b,i in [('keep',0),('noise',1),('split',3),('unanimous',3)]]
        active = np.flatnonzero(support)
        assert all(histories['counts'][b] for b in active)
        rows = []
        for bits in itertools.product((0,1),repeat=len(active)):
            gates = [int(b) for b,v in zip(active,bits) if v]
            rows.append([gates,(baseline+diffs[gates].sum(0)).tolist()])
        out[policy] = dict(support=support.tolist(),variants=rows)
    result = dict(domain=histories,policies=out,example=example,
                  source=hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest())
    run.env.env.write(dest/'domain.json',result)
    print(histories['counts'],example,out[fit['logged']['route']])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    search(Path(sys.argv[1]))
