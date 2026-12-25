"""T1174: paired inquiry objectives under three supervision budgets."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent/'inquiry_1173'
sys.path.insert(0,str(PRIOR))
import run1173 as old
import numpy as np
from person import digest, encode

env = old.prev
NEW = ('logged','paired','dense')
POLICIES = (*NEW,'legacy','alternate','oldest','random')
CONTROLS = ('legacy/own','alternate/own','oldest/own','alternate/full','alternate/latest')


def guard():
    old.guard()
    if (HERE/'STOP').exists():
        raise RuntimeError('STOP')


def training_worlds(seeds):
    ws = env.worlds(seeds)
    _,k,m,y,_,_,_ = env.ledger(ws,'random',list(env.TRAIN)*(len(ws)//8))
    # Generate both candidate addresses before the independent action coin.
    rng = np.random.default_rng(1174000+seeds[0])
    order = rng.random(k.shape).argsort(axis=2)
    ranks = np.take_along_axis(k,order,axis=2)
    cand = np.stack([np.take_along_axis(order,(ranks==c).argmax(2)[...,None],axis=2)[...,0] for c in (0,1)],2)
    coin = rng.integers(2,size=k.shape[:2])
    sel = np.where(k.min(2)==k.max(2),k[:,:,0],coin)
    q = np.take_along_axis(cand,sel[...,None],axis=2)[...,0]
    return k,(m==y).astype(int),cand,q


def classify(mem,trained):
    f = env.features(np.repeat(mem,2,axis=0),np.tile([0,1],len(mem)))
    return (env.predict(f,trained,'own')>=.5).reshape(-1,2)


def observed(k,q,hit,trained):
    # No unselected outcomes or training branch metadata enter this function.
    selected = np.take_along_axis(k,q[...,None],axis=2)[...,0]
    logs = env.records(selected,hit)
    i,j = np.where(np.ptp(k[:,:26],axis=2)>0)
    choice = selected[i,j]
    padded = np.pad(selected,((0,0),(2,0)),constant_values=-1)
    pending = np.column_stack((padded[i,j+1],padded[i,j]))
    base,cross,age,*_ = old.signals(logs[i,j],pending,k[i,j],trained)
    design = old.design(base,cross)
    x = design[:,1]-design[:,0]
    weights = (1+np.ptp(k,axis=2))*(k==selected[...,None]).sum(2)
    scores = np.zeros((len(i),2),int)
    for d in range(4):
        t = j+d+3
        mem = logs[i,t].copy()
        for a in (0,1):
            if a:
                mem[:,d] = -1
            out = classify(mem,trained)[np.arange(len(i)),selected[i,t]]
            scores[:,a] += weights[i,t]*(out!=hit[i,t])
    reward = 2*(2*choice-1)*(scores[:,1]-scores[:,0])
    return dict(x=x,age=age,logged=reward,scores=scores,i=i,j=j,choice=choice,
                logs=logs,selected=selected,hit=hit,weights=weights)


def dataset(seeds,trained):
    k,truth,cand,q = training_worlds(seeds)
    chosen = np.zeros_like(k,bool)
    np.put_along_axis(chosen,q[...,None],True,axis=2)
    def sparse(labels):
        hit = np.take_along_axis(labels,q[...,None],axis=2)[...,0]
        return observed(k,q,hit,trained)
    a = sparse(truth)
    altered = sparse(truth ^ ~chosen)
    for name in a:
        assert np.array_equal(a[name],altered[name]),name
    del altered
    guard()
    i,j = a['i'],a['j']
    paired = chosen.copy()
    paired[i,j,cand[i,j,1-a['choice']]] = True
    dense = paired.copy()
    errors = np.zeros((len(i),2),int)
    sampled = np.zeros_like(errors)
    for d in range(4):
        t = j+d+3
        dense[i,t] = True
        for c in (0,1):
            mem = a['logs'][i,t].copy()
            mem[:,d] = 2*c+truth[i,j,cand[i,j,c]]
            pred = classify(mem,trained)
            bad = np.take_along_axis(pred,k[i,t],axis=1)!=truth[i,t]
            sampled[:,c] += a['weights'][i,t]*bad[np.arange(len(i)),q[i,t]]
            errors[:,c] += bad.sum(1)
    assert np.array_equal(sampled[np.arange(len(i)),a['choice']],a['scores'][:,0])
    a['paired'] = sampled[:,0]-sampled[:,1]
    a['dense'] = errors[:,0]-errors[:,1]
    potentials = 2*np.array([-1,1])*(a['scores'][:,1,None]-sampled)
    assert np.array_equal(potentials.sum(1),2*a['paired'])
    assert np.array_equal(potentials[np.arange(len(i)),a['choice']],a['logged'])
    a['errors'] = errors
    a['meta'] = dict(n=len(i),worlds=len(seeds),labels=[int(z.sum()) for z in (chosen,paired,dense)],
                     probes=digest([q.tolist(),a['hit'].tolist(),cand.tolist()]),
                     reward_hash=digest([a[name].tolist() for name in NEW]),
                     sign={m:[int((a[m]<0).sum()),int((a[m]==0).sum()),int((a[m]>0).sum())] for m in NEW},
                     deviations={m:float(np.mean((a[m]-a['dense'])**2)) for m in NEW},
                     unobserved_flips=int((~chosen).sum()),identity_rows=len(i))
    return a


def fit_policy():
    legacy = env.last.read(PRIOR/'results/report.json')['fit']
    assert old.bases()=={k:legacy[k] for k in ('own','full')}
    a = dataset(range(224000,224768),legacy)
    x = a['x']
    models = {'legacy':legacy['probe']}
    for key in NEW:
        coeff = np.linalg.solve(x.T@x+8*np.eye(x.shape[1]),x.T@a[key])
        models[key] = dict(coef=coeff.tolist(),mse=float(np.mean((x@coeff-a[key])**2)))
    return dict(models=models,base={k:legacy[k] for k in ('own','full','local')},training=a['meta'])


def validation(fit):
    a = dataset(range(225200,225328),fit['base'])
    cap = a['age'].max(1)>=4
    records = {}
    for model,params in fit['models'].items():
        score = a['x']@params['coef']
        for gated in (False,True):
            # Equal ranks use the actual logged candidate on this diagnostic only.
            value = np.where(cap,a['age'][:,1]-a['age'][:,0],score) if gated else score
            choose = np.where(value==0,a['choice'],(value>0).astype(int))
            cost = a['errors'][np.arange(len(choose)),choose]
            regret = cost-a['errors'].min(1)
            records[model+('/cap' if gated else '/raw')] = [int(cost.sum()),int(regret.sum()),
                int(((regret==0)&(a['dense']!=0)).sum()),int((regret>0).sum()),int((value==0).sum())]
    return dict(meta=a['meta'],policies=records,coverage=int(cap.sum()),minimum=int(a['errors'].min(1).sum()),
                equal=int((a['dense']==0).sum()))


def params(fit,policy):
    return dict(**fit['base'],probe=fit['models'].get(policy,fit['models']['legacy']))


def summarize(rows,n,demo):
    totals = {k:v.sum(0).tolist() for k,v in rows.items()}
    primary,miss,tests,gates = {},{},{},{}
    draws = np.random.default_rng(1174).integers(n,size=(5000,n))
    for policy in POLICIES:
        for reader in old.READERS:
            name = policy+'/'+reader
            all_cases = sum(rows[b+'/'+name] for b in old.ARMS[2:])
            primary[name] = int(all_cases[:,2].sum())
            miss[name] = int(all_cases[:,4].sum())
            if name=='logged/own':
                reference = all_cases[:,2]
                continue
            diff = reference-all_cases[:,2]
            ci = np.quantile(diff[draws].mean(1),[.025,.975]).tolist()
            tests[name] = dict(diff=int(diff.sum()),ci=ci,wins=int((diff<0).sum()),ties=int((diff==0).sum()))
            if name in CONTROLS:
                gates[name] = ci[1]<0
    for b,j in [('keep',0),('noise',1),('split',3),('unanimous',3)]:
        gates[b] = totals[b+'/logged/own'][j]<=totals[b+'/alternate/own'][j]
    gates['coverage'] = miss['logged/own']<=miss['alternate/own']
    gates['core'] = demo['mismatch']==0
    return dict(primary=primary,miss=miss,tests=tests,gates=gates,totals=totals,passed=all(gates.values()) if n>1 else None)


def main(dest,pilot):
    guard()
    dest.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    fit = fit_policy()
    train_time = time.perf_counter()-start
    val = validation(fit)
    seeds = [224999] if pilot else list(range(225000,225128))
    ws = env.worlds(seeds)
    order = np.array([w['order'] for w in ws])
    rows = {}
    with (dest/'events.jsonl.gz').open('xb') as file,gzip.GzipFile(filename='',fileobj=file,mode='wb',mtime=0) as f:
        for w in ws:
            f.write(encode(w)+b'\n')
        for arm in old.ARMS:
            _,k,m,y,_,_,cut = env.ledger(ws,'alternate',[arm]*len(ws))
            for policy in POLICIES:
                guard()
                model = params(fit,policy)
                route = 'probe' if policy in fit['models'] else policy
                q,ans,sel,accept,_ = old.simulate(k,m,y,cut,order,arm,route,model)
                if 'full' not in accept:
                    pad = np.pad(ans,((0,0),(0,3)))
                    log = env.records(sel,pad)
                    raw = env.features(np.repeat(log.reshape(-1,8),2,axis=0),np.tile([0,1],len(ws)*32))
                    accept['full'] = (env.predict(raw,model,'full')>=.5).reshape(len(ws),32,2)
                    accept['latest'] = env.baseline(sel,pad,(.03,.05))[0]
                if policy=='logged':
                    ref = (m ^ ~np.take_along_axis(accept['own'],k,axis=2))!=y
                    if arm=='return':
                        demo = old.live(ws[0],k[0],m[0],y[0],model)
                        expected = m[0] ^ ~np.take_along_axis(accept['own'][0],k[0],axis=1)
                        demo['mismatch'] = sum(int(item['q']!=q[0,t])+int(np.count_nonzero(item['answers']!=expected[t]))
                                               for t,item in enumerate(demo['trace'][1:]))
                        env.env.write(dest/'core.json',demo)
                prefix = arm+'/'+policy+'/'
                for reader,value in accept.items():
                    rows[prefix+reader] = old.score(k,m,y,cut,arm,sel,value,ref)
                for i,s in enumerate(seeds):
                    detail = {r:[np.packbits(v[i].ravel(),bitorder='little').tolist(),rows[prefix+r][i].tolist()] for r,v in accept.items()}
                    f.write(encode([arm,policy,s,q[i].tolist(),ans[i].tolist(),detail])+b'\n')
    report = summarize(rows,len(ws),demo)
    paths = [HERE/p for p in ('PLAN.md','run1174.py','audit.py')]+[PRIOR/p for p in ('run1173.py','audit.py','results/report.json')]
    src = env.last.read(PRIOR/'results/report.json')['sources']
    paths += [(ROOT/p if (ROOT/p).is_file() else ROOT/'github_core'/p) for p in src if not p.startswith('research/inquiry_1173/')]
    report.update(seeds=seeds,columns=old.COLUMNS,fit=fit,validation=val,train_seconds=train_time,seconds=time.perf_counter()-start,
                  python=sys.version.split()[0],numpy=np.__version__,sources={p.relative_to(ROOT).as_posix():env.env.prev.base.twins.prev.sha(p) for p in paths})
    env.env.write(dest/'report.json',report)
    print('worlds',len(seeds),'core',demo['mismatch'],'criteria',report['passed'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args = cli.parse_args()
    main(args.dest,args.pilot)
