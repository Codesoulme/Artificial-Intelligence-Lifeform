"""Scalar reconstruction of randomized logs, counterfactual targets and adaptive trajectories."""
import gzip
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/'inquiry_1173'
spec = importlib.util.spec_from_file_location('previous_audit',PRIOR/'audit.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
import numpy as np
from person import digest

old = prior.old
POLICIES = ['logged','paired','dense','legacy','alternate','oldest','random']
NEW = POLICIES[:3]


def history(records,c,blank=None):
    v = [2*c-1]+[0]*16
    rank = 0
    for age,sym in enumerate(records):
        if age==blank or sym//2!=c:
            continue
        rank += 1
        v[rank] = 2*(sym%2)-1
        v[rank+8] = 8-age
        if rank==4:
            break
    return tuple(v)


def verify_dataset(seeds,fit,p,meta,validation=None):
    arms = ['keep','split','unanimous','both','pulse3','pulse7','split3','unanimous7']
    rng = np.random.default_rng(1174000+seeds[0])
    priority = rng.random((len(seeds),32,4))
    coins = rng.integers(2,size=(len(seeds),32))
    qlog,labels,candidates = [],[],[]
    features,ages,actions,costs = [],[],[],[]
    targets = {m:[] for m in NEW}
    dense_count = 0
    for i,w0 in enumerate(old.source.env.worlds(seeds)):
        w = old.source.extend(w0)
        truth = [[old.target(w,t,j,arms[i%8]) for j in range(4)] for t in range(32)]
        types = [[old.vote(v)[0] for v in row] for row in w['votes']]
        cand,q,k,h,weights = [],[],[],[],[]
        for t,row in enumerate(types):
            addresses = sorted(range(4),key=lambda j:priority[i,t,j])
            pair = [next((j for j in addresses if row[j]==c),addresses[0]) for c in (0,1)]
            cand.append(pair)
            j = pair[coins[i,t]]
            q.append(j);k.append(row[j]);h.append(truth[t][j])
            weights.append(len(set(row))*row.count(row[j]))
        qlog.append(q);labels.append(h);candidates.append(cand)
        seen = set(enumerate(q))
        mem = [[2*k[u]+h[u] for u in range(t-3,max(-1,t-11),-1)] for t in range(32)]
        for j in range(26):
            if len(set(types[j]))==1:
                continue
            seen.update((j,addr) for addr in cand[j])
            parts = [prior.features(mem[j],k[max(0,j-2):j],types[j],c,p) for c in (0,1)]
            x = [prior.row(b+extra) for b,extra,_,_ in parts]
            features.append([v-u for u,v in zip(*x)])
            ages.append([a[2] for a in parts]);actions.append(k[j])
            sampled = [0,0,0]
            dense = [0,0]
            for d in range(4):
                t = j+3+d
                seen.update((t,addr) for addr in range(4))
                for c in (0,1):
                    changed = mem[t].copy()
                    changed[d] = 2*c+truth[j][cand[j][c]]
                    decision = [int(p('own',history(changed,z))>=.5) for z in (0,1)]
                    sampled[c] += weights[t]*int(decision[k[t]]!=h[t])
                    dense[c] += sum(decision[types[t][a]]!=truth[t][a] for a in range(4))
                skipped = int(p('own',history(mem[t],k[t],d))>=.5)
                sampled[2] += weights[t]*int(skipped!=h[t])
            values = [2*(sampled[0]-sampled[2]),2*(sampled[2]-sampled[1])]
            targets['logged'].append(values[k[j]])
            targets['paired'].append(sampled[0]-sampled[1])
            targets['dense'].append(dense[0]-dense[1])
            assert sum(values)==2*targets['paired'][-1]
            costs.append(dense)
        dense_count += len(seen)
    n = len(ages)
    assert digest([qlog,labels,candidates])==meta['probes']
    assert digest([targets[m] for m in NEW])==meta['reward_hash']
    assert meta['n']==n==meta['identity_rows'] and meta['unobserved_flips']==96*len(seeds)
    assert meta['labels']==[32*len(seeds),32*len(seeds)+n,dense_count]
    a = np.array(features)
    for m in NEW:
        y = np.array(targets[m])
        assert meta['sign'][m]==[int((y<0).sum()),int((y==0).sum()),int((y>0).sum())]
        assert abs(meta['deviations'][m]-np.mean((y-np.array(targets['dense']))**2))<1e-9
        if validation is None:
            b = np.array(fit['models'][m]['coef'])
            residual = a@b-y
            assert max(abs(a.T@residual+8*b))<1e-7
            assert abs(np.mean(residual**2)-fit['models'][m]['mse'])<1e-9
    if validation is not None:
        assert validation['equal']==targets['dense'].count(0)
        assert validation['coverage']==sum(max(v)>=4 for v in ages)
        assert validation['minimum']==sum(min(pair) for pair in costs)
        for m in POLICIES[:4]:
            coef = fit['models'][m]['coef']
            for cap in (False,True):
                result = [0]*5
                for x,age,choice,pair in zip(features,ages,actions,costs):
                    v = sum(z*u for z,u in zip(x,coef))
                    if cap and max(age)>=4:
                        v = age[1]-age[0]
                    error = pair[choice if v==0 else int(v>0)]
                    result[0] += error
                    result[1] += error-min(pair)
                    result[2] += int(error==min(pair) and pair[0]!=pair[1])
                    result[3] += int(error>min(pair))
                    result[4] += int(v==0)
                assert result==validation['policies'][m+('/cap' if cap else '/raw')]


def replay(w,arm,policy,q,hits,detail,fit,p,ref):
    start = w['cut']+{'return':5,'noise':3}.get(arm,0)
    affected = {'split':{1},'unanimous':{0},'both':{0,1},'return':{0,1}}.get(arm,set())
    assert len(q)==32 and len(hits)==29 and set(detail)==set(prior.READERS)
    mem,wait,latest = [],[],[1,1]
    reached = {}
    rows = {m:[0]*14 for m in prior.READERS}
    model = fit['base']|dict(probe=fit['models'].get(policy,fit['models']['legacy']))
    route = 'probe' if policy in fit['models'] else policy
    for t in range(32):
        if t>=3:
            j = t-3
            c = wait.pop(0)
            hit = old.target(w,j,q[j],arm)^int(arm=='noise' and j==w['cut'])
            assert hit==hits[j]
            mem = [2*c+hit]+mem[:7]
            latest[c] = hit
            if c in affected and j>=start and t<start+8:
                reached.setdefault(c,t-start)
        choice,own,full,_ = prior.ask(w,t,route,mem,wait,model,p)
        assert choice==q[t],(w['seed'],arm,policy,t,q[t],choice)
        wait.append(old.vote(w['votes'][t][choice])[0])
        values = {'own':own,'full':full,'latest':latest}
        for m,decision in values.items():
            assert decision==[(detail[m][0][t//4]>>(2*(t%4)+c))&1 for c in (0,1)]
            rows[m][7] += wait[-1]
        for j,v in enumerate(w['votes'][t]):
            c = old.vote(v)[0]
            truth = old.target(w,t,j,arm)
            if policy=='logged':
                ref[t,j] = own[c]!=truth
            for name,decision in values.items():
                score = rows[name]
                bad = int(decision[c]!=truth)
                score[0] += bad
                if 0<=t-start<8:
                    score[1] += bad
                    score[3] += bad*int(len(affected)==1 and c not in affected)
                    if t-start>=3:
                        score[2] += bad
                        score[8] += int(bad and not ref[t,j])
                        score[9] += int(not bad and ref[t,j])
                        score[10+int(bool(reached))] += bad
                        if c in affected and c not in reached:
                            score[12] += bad
                            score[13] += 1
    for m,v in rows.items():
        v[4:7] = [len(affected)-len(reached),sum(reached.values()),len(reached)]
        assert v==detail[m][1],(w['seed'],arm,policy,m,v,detail[m][1])
    return rows


def audit(dest):
    r = json.loads((dest/'report.json').read_bytes())
    seeds = r['seeds']
    assert seeds in ([224999],list(range(225000,225128)))
    fit = r['fit']
    legacy = json.loads((PRIOR/'results/report.json').read_bytes())['fit']
    assert fit['base']=={k:legacy[k] for k in ('own','full','local')} and fit['models']['legacy']==legacy['probe']
    p = old.scorer(fit['base'])
    verify_dataset(range(224000,224768),fit,p,fit['training'])
    verify_dataset(range(225200,225328),fit,p,r['validation']['meta'],r['validation'])
    rows,ws = {},{}
    with gzip.open(dest/'events.jsonl.gz','rt') as f:
        for w in old.source.env.worlds(seeds):
            v = json.loads(next(f))
            assert v==old.source.extend(w)
            ws[w['seed']] = v
        for arm in prior.ARMS:
            reference = {s:{} for s in seeds}
            for policy in POLICIES:
                for s in seeds:
                    b,method,num,q,ans,detail = json.loads(next(f))
                    assert (b,method,num)==(arm,policy,s)
                    scores = replay(ws[s],arm,policy,q,ans,detail,fit,p,reference[s])
                    if arm=='return' and policy=='logged' and s==seeds[0]:
                        first = q,ans,detail
                    for m,v in scores.items():
                        rows.setdefault(f'{arm}/{policy}/{m}',[]).append(v)
        assert not f.read()
    totals = {k:np.sum(v,axis=0).tolist() for k,v in rows.items()}
    assert totals==r['totals']
    core = json.loads((dest/'core.json').read_bytes())
    prior.check_core(core,ws[seeds[0]],first,fit['base']|dict(probe=fit['models']['logged']),p)
    names = [k[5:] for k in rows if k.startswith('keep/')]
    primary = {m:sum(np.array(rows[b+'/'+m])[:,2] for b in prior.ARMS[2:]) for m in names}
    miss = {m:sum(totals[b+'/'+m][4] for b in prior.ARMS[2:]) for m in names}
    assert {m:int(z.sum()) for m,z in primary.items()}==r['primary'] and miss==r['miss']
    draws = np.random.default_rng(1174).integers(len(seeds),size=(5000,len(seeds)))
    gates = dict(core=True,coverage=miss['logged/own']<=miss['alternate/own'])
    for m,v in primary.items():
        if m=='logged/own':
            continue
        diff = primary['logged/own']-v
        ci = np.percentile(diff[draws].mean(1),[2.5,97.5]).tolist()
        assert r['tests'][m]==dict(diff=int(diff.sum()),ci=ci,wins=int((diff<0).sum()),ties=int((diff==0).sum()))
        if m in ['legacy/own','alternate/own','oldest/own','alternate/full','alternate/latest']:
            gates[m] = ci[1]<0
    for b,j in [('keep',0),('noise',1),('split',3),('unanimous',3)]:
        gates[b] = totals[b+'/logged/own'][j]<=totals[b+'/alternate/own'][j]
    assert gates==r['gates'] and r['passed']==(all(gates.values()) if len(seeds)>1 else None)
    print('verified',len(seeds)*126,'trajectories, scalar training rewards, 33 states and 16 resumed steps')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    audit(Path(sys.argv[1]))
