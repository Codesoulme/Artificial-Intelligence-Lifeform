"""Equal-cost verification experiment, synthetic data only. Python 3.11 and NumPy."""
import os
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
import argparse
import gzip
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np

HOME = Path(__file__).resolve().parent
CASES = ('stable', 'swap', 'independent')
POLICIES = ('random', 'margin', 'learned')


def check():
    dirs = [HOME, HOME.parent, HOME.parents[1], Path.cwd()]
    if 'SPORA_LEAD' in os.environ:
        lead = Path(os.environ['SPORA_LEAD'])
        dirs.extend([lead, lead/'research', lead/'research'/HOME.name, lead.parents[2]])
    if any((d/'STOP').exists() for d in dirs):
        raise RuntimeError('STOP')


def generate(seed, case, switch=8):
    rng = random.Random(seed)
    roles = rng.sample(range(3), 3)
    initial = [[0, 0] for _ in roles]
    batches = []
    for t in range(-2, 16):
        visible, key = [], []
        for j in range(4):
            old = rng.randrange(2)
            truth = rng.randrange(2)
            u, v, w = rng.random(), rng.random(), rng.random()
            errors = [u >= .95, v >= .60, (w if case == 'independent' else v) >= .60]
            if t >= switch and case != 'stable':
                errors[0], errors[1] = errors[1], errors[0]
            answers = [truth ^ errors[i] for i in roles]
            if t < 0:
                for s, a in enumerate(answers):
                    initial[s][int(a != truth)] += 1
            else:
                visible.append([4*t+j, old, 1-old, answers])
                key.append(truth)
        if t >= 0:
            batches.append((visible, key, rng.randrange(4)))
    return initial, batches


def predict(counts, visible):
    weights = [(g+1)/(g+b+2) for g,b in counts]
    order = sorted(range(3), key=lambda i: (-weights[i], i))
    features, decisions = [], []
    for _, old, claim, replies in visible:
        balance = sum(w if v == claim else -w for w,v in zip(weights,replies))
        chosen = claim if balance > 1e-10 else old
        margin = abs(balance)/sum(weights)
        disagree = [int(replies[i] != chosen) for i in order]
        features.append([1., margin, *disagree, *[weights[i] for i in order],
                         *[weights[i]*d for i,d in zip(order,disagree)]])
        decisions.append(chosen)
    return features, decisions


def update(counts, replies, observed):
    return [[.8*g+int(a==observed), .8*b+int(a!=observed)]
            for (g,b),a in zip(counts,replies)]


def fit():
    x, y = [], []
    for seed in range(41000,41128):
        check()
        cut = random.Random(seed+900).randrange(3,14)
        counts,batches = generate(seed, 'stable' if seed%2 else 'swap',cut)
        for batch,key,r in batches:
            feats, pred = predict(counts,batch)
            x.append(feats[r])
            y.append(int(pred[r] != key[r]))
            counts = update(counts,batch[r][3],key[r])
    x,y = np.array(x),np.array(y)
    theta = np.zeros(x.shape[1])
    for i in range(400):
        p = 1/(1+np.exp(-(x@theta)))
        theta -= .5*(x.T@(p-y)/len(x)+.001*theta)
    return theta


def choose(method, features, random_index, theta):
    if method == 'random':
        return random_index
    if method == 'margin':
        return min(range(4),key=lambda i:features[i][1])
    return int(np.argmax(np.asarray(features)@theta))


def trajectory(start, batches, method, adaptive, theta):
    counts = start
    log = []
    for batch, key, r in batches:
        features, pred = predict(counts,batch)
        q = choose(method,features,r,theta)
        observed = key[q]
        final = pred.copy()
        final[q] = observed
        if adaptive:
            counts = update(counts,batch[q][3],observed)
        log.append([pred,q,observed,final,counts])
    return log


def score(start, batches, log, method, adaptive, theta):
    # Reconstruct votes and updates from the ledger, independently of the online state.
    state = [v.copy() for v in start]
    scores = []
    assert len(log)==len(batches)==16
    for t, ((batch,key,r),(pred,q,obs,final,saved)) in enumerate(zip(batches,log,strict=True)):
        assert len(batch)==len(key)==len(pred)==len(final)==4 and 0<=q<4 and obs==key[q]
        weights = [(v[0]+1)/(sum(v)+2) for v in state]
        wrong = miss = 0
        for j,(addr,old,claim,replies) in enumerate(batch):
            assert addr==t*4+j and claim==1-old and len(replies)==3
            support = sum(weights[s] for s in range(3) if replies[s]==claim)
            assert pred[j]==(claim if 2*support>sum(weights)+1e-10 else old)
            assert final[j]==(key[j] if j==q else pred[j])
            wrong += int(final[j]!=old and old==key[j])
            miss += int(final[j]==old and old!=key[j])
        feats,_ = predict(state,batch)
        assert q==choose(method,feats,r,theta)
        if adaptive:
            for s,a in enumerate(batch[q][3]):
                state[s]=[v*.8 for v in state[s]]
                state[s][int(a!=obs)]+=1
        assert saved==state
        scores.append([wrong,miss,int(pred[q]!=obs),sum(v!=k for v,k in zip(pred,key))])
        assert wrong+miss+scores[-1][2]==scores[-1][3]
    return scores


def main(out,pilot):
    check()
    out.mkdir(parents=True,exist_ok=False)
    clock=time.perf_counter()
    theta=fit()
    train_time=time.perf_counter()-clock
    seeds=[116300] if pilot else list(range(116301,116349))
    rows={}
    with (out/'events.jsonl.gz').open('xb') as stream, gzip.GzipFile(fileobj=stream,mode='wb',mtime=0) as evidence:
        for seed in seeds:
            check()
            warm, reference=generate(seed,'stable')
            for case in CASES:
                initial,batches=generate(seed,case)
                assert all((k,r)==(k0,r0) and [a[:3] for a in b]==[a[:3] for a in b0]
                           for (b,k,r),(b0,k0,r0) in zip(batches,reference,strict=True))
                if case=='swap':
                    assert initial==warm and batches[:8]==reference[:8]
                logs={}
                for adaptive in (False,True):
                    for method in POLICIES:
                        name=('adapt-' if adaptive else 'fixed-')+method
                        log=trajectory(initial,batches,method,adaptive,theta)
                        scores=score(initial,batches,log,method,adaptive,theta)
                        # Flip all unopened labels. A causal policy must preserve the complete trace.
                        hidden=[(b,[v if j==entry[1] else 1-v for j,v in enumerate(k)],r)
                                for (b,k,r),entry in zip(batches,log,strict=True)]
                        assert log==trajectory(initial,hidden,method,adaptive,theta)
                        rows.setdefault(case+'/'+name,[]).append(scores)
                        logs[name]=log
                evidence.write((json.dumps([seed,case,initial,batches,logs],separators=(',',':'))+'\n').encode())
    totals={}
    for k,v in rows.items():
        a=np.array(v)
        totals[k]={name:a[:,i:j].sum(axis=(0,1)).tolist() for name,i,j in [('all',0,16),('early',8,10),('late',8,16),('before',0,8)]}
    rng=np.random.default_rng(1163)
    groups=rng.integers(0,len(seeds),(5000,len(seeds)))
    differences={}
    passed=True
    for baseline in ('random','margin'):
        for case in CASES:
            a,b=[np.array(rows[case+'/adapt-'+m])[:,:,:2] for m in ('learned',baseline)]
            d=(a-b)[:,8:].sum(axis=(1,2))
            ci=np.quantile(d[groups].mean(axis=1),[.025,.975]).tolist()
            differences[case+'/'+baseline]=[int(d.sum()),ci,int((d<0).sum()),int((d==0).sum()),int((d>0).sum())]
            if case=='swap':passed &= bool(ci[1]<0 and d.sum()<0 and ((a-b)[:,8:].sum(axis=(0,1))<=0).all())
            if case=='stable':passed &= bool(a.sum()<=b.sum())
    report=dict(seeds=seeds,weights=theta.tolist(),train_seconds=train_time,seconds=time.perf_counter()-clock,
                result=passed if not pilot else None,totals=totals,differences=differences,numpy=np.__version__,
                columns=['wrong','miss','fixed_by_check','initial_errors'],
                source={f:hashlib.sha256((HOME/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in ['run.py','PLAN.md']})
    (out/'report.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n',encoding='utf8')
    print('worlds',len(seeds),'criterion',report['result'],flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('--pilot',action='store_true')
    opts=cli.parse_args()
    main(opts.out,opts.pilot)
