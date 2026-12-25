"""Duration x delay. All worlds are synthetic. Publish only into a new directory."""
import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent/'history_1170'
sys.path.insert(0, str(PRIOR))
import study1170 as net
import numpy as np
from person import digest, encode
from length import collapse

env = net.old
METHODS = ('locked', 'locked_short', 'plain', 'plain_short', 'mixed', 'mixed_short', 'table', 'latest', 'bayes')
DELAYS = (1, 3, 5)
DURATIONS = (2, 5, 8)
PHASES = ('before', 'pulse', 'blind', 'other', 'one', 'several', 'tail')


def guard():
    net.guard()
    if (HERE/'STOP').exists():
        raise RuntimeError('STOP')


def read(path):
    return json.loads(path.read_bytes())


def fit():
    worlds = env.worlds(range(219200, 219712))
    branches = [env.BRANCHES[i%4] for i in range(len(worlds))]
    schedules = [0 if i%4 != 3 or (i//4)%2 == 0 else (3,6)[(i//8)%2] for i in range(len(worlds))]
    assert schedules.count(3) == schedules.count(6) == 32
    trained = {}
    for name in ('plain', 'mixed'):
        guard()
        if name == 'mixed':
            for w, d in zip(worlds, schedules):
                if d:
                    j = w['cut'] + d
                    w['truth']['both'][j:] = w['truth']['keep'][j:]
        q, _, _, _, (k, y) = env.ledger(worlds, 'alternate', branches)
        if name == 'plain':
            base = q, k, y
        else:
            assert np.array_equal(base[0], q) and np.array_equal(base[1], k)
            for i,d in enumerate(schedules):
                j = worlds[i]['cut']+d if d else 24
                assert np.array_equal(y[i]^base[2][i], np.arange(24)>=j)
        codes = np.take_along_axis(net.histories(k,y), k[...,None], axis=2)[...,0]
        for short in (False,True):
            used = np.array([0]+[collapse(h) for h in range(1,32)])[codes] if short else codes
            count = np.zeros((2,32),int)
            yes = np.zeros_like(count)
            np.add.at(count, (k,used), 1)
            np.add.at(yes, (k,used), y)
            model = net.train(count,yes)
            model.update(count=count.tolist(), yes=yes.tolist(), probes=digest([q.tolist(),k.tolist(),y.tolist()]))
            trained[name+('_short' if short else '')] = model
    trained['locked'] = read(PRIOR/'results/report.json')['fit']
    trained['locked_short'] = read(PRIOR/'results/length.json')['fit']
    return trained


def decisions(trained):
    # Exhaustively evaluate the networks on all legal inputs, once for fast replay.
    code = np.arange(1,32)[:,None].repeat(2,axis=1)
    short = np.array([collapse(i) for i in range(1,32)])[:,None].repeat(2,axis=1)
    choice = {}
    for name,p in trained.items():
        choice[name] = net.rnn(short if name.endswith('_short') else code,p).T >= .5
    m = trained['mixed']
    choice['table'] = (np.array(m['yes'])[:,1:]+1)/(np.array(m['count'])[:,1:]+2) >= .5
    choice['latest'] = code.T%2 == 1
    return np.stack([choice[m] for m in METHODS[:-1]])


def extend(w):
    rng = np.random.default_rng(900000+w['seed'])
    last = (np.array(w['votes'][-1]).sum(-1) >= 2).astype(int)
    flips = (rng.random((8,4)) < .15).astype(int)
    m = last ^ np.bitwise_xor.accumulate(flips,axis=0)
    divided = rng.random((8,4)) < .6
    dissent = rng.integers(3,size=(8,4))
    votes = m[:,:,None] ^ (divided[:,:,None] & (dissent[:,:,None] == np.arange(3)))
    miss = rng.random((8,4)) >= np.where(divided,.9,.95)
    truth = m ^ miss ^ (divided & w['reverse'])
    out = dict(seed=w['seed'], cut=w['cut'], votes=w['votes']+votes.tolist(),
               order=w['order']+rng.integers(4,size=8).tolist(), keep=w['truth']['keep']+truth.tolist())
    out['query'] = env.schedule(out,'alternate')
    return out


def stream(k, y, lag, patterns, grid):
    # No access to cut times, branch names or unqueried targets here.
    hazard, noise = grid
    n, steps = k.shape
    ix = np.arange(n)
    state = np.ones((n,2),int)
    prob = np.full((n,2),.5)
    last = np.full((n,2),-24)
    codes, follow = [], []
    for t in range(steps):
        j = t-lag
        if j >= 0:
            c = k[:,j]
            ok = y[:,j]
            key = ix,c
            state[key] = net.step(state[key],ok)
            prior = .5+(prob[key]-.5)*(1-2*hazard)**(j-last[key])
            like = np.where(ok,1-noise,noise)
            prob[key] = prior*like/(prior*like+(1-prior)*(1-like))
            last[key] = j
        codes.append(state.copy())
        values = patterns[:,np.arange(2),state-1]
        follow.append(np.concatenate([values,(prob>=.5)[None]],axis=0))
    return np.stack(codes,axis=1),np.stack(follow,axis=2)


def phases(k, kinds, start, end, lag):
    t = np.arange(k.shape[1])[None,:,None]
    returned = (t >= end[:,None,None]) & (k[:,:,None] == np.arange(2))
    counts = np.zeros_like(returned,int)
    counts[:,lag:] = returned[:,:-lag].cumsum(1)
    received = np.take_along_axis(counts,kinds,axis=2)
    offset = t-end[:,None,None]
    part = np.select([t<start[:,None,None],offset<0,offset>=8,offset<lag,received==0,received==1],
                     [0,1,6,2,3,4],default=5)
    return part,counts


def pair(part, a, b):
    # First arm relative to second, disjoint mistakes and correct rescues.
    rows = []
    for p in range(len(PHASES)):
        mask = part==p
        rows.append([int(z.sum()) for z in (mask,mask&a,mask&b,mask&a&~b,mask&~a&b)])
    return rows


def retrospective(patterns):
    out = {}
    with gzip.open(PRIOR/'results/events.jsonl.gz','rt') as f:
        worlds = [json.loads(next(f)) for _ in range(128)]
        for line in f:
            group,s,q,ans,code,preds = json.loads(line)
            if group != 'alternate/return':
                continue
            w = worlds[s-218000]
            assert w['seed']==s and s not in out
            votes = np.array(w['votes'])
            kind = (np.ptp(votes,axis=-1)>0).astype(int)
            selected = kind[np.arange(24),q]
            start = np.array([w['cut']])
            parts,_ = phases(selected[None],kind[None],start,start+5,3)
            h = np.take_along_axis(np.array(code),kind,axis=1)
            majority = votes.sum(-1)>1
            answers = majority ^ ~patterns[:2,kind,h-1]
            assert answers[0].tolist()==preds['rnn'][1]
            bad = answers != np.array(w['truth']['return'])
            out[str(s)] = pair(parts[0],bad[0],bad[1])
    totals = np.sum(list(out.values()),axis=0)
    assert len(out)==128 and totals.sum(0).tolist()==[12288,5048,4662,501,115]
    return dict(worlds=out,totals=totals.tolist())


def pack(a):
    return np.packbits(a,axis=-1,bitorder='little').reshape(a.shape[0],a.shape[1],-1).tolist()


def evaluate(ws, patterns, grid, f):
    n = len(ws)
    cut = np.array([w['cut'] for w in ws])
    keep = np.array([w['keep'] for w in ws])
    votes = np.array([w['votes'] for w in ws])
    kind = (np.ptp(votes,axis=-1)>0).astype(int)
    majority = votes.sum(-1)>1
    q = np.array([w['query'] for w in ws])
    ii = np.arange(n)[:,None],np.arange(32),q
    k = kind[ii]
    tick = np.arange(32)[None,:,None]
    rows = {}
    for lag in DELAYS:
        for world in ('keep','both',*DURATIONS):
            guard()
            key = str(lag)+'/'+str(world)
            end = cut+(world if isinstance(world,int) else 32)
            target = keep ^ ((tick>=cut[:,None,None]) & (tick<end[:,None,None]) & (world!='keep'))
            y = (target[ii]==majority[ii]).astype(int)
            codes, follow = stream(k,y,lag,patterns,grid)
            for j in (0,9,17,26,31):
                changed = y.copy()
                changed[:,j:] ^= 1
                check, alt = stream(k,changed,lag,patterns,grid)
                assert np.array_equal(check[:,:j+lag],codes[:,:j+lag])
                assert np.array_equal(alt[:,:,:j+lag],follow[:,:,:j+lag])
            accept = np.take_along_axis(follow,kind[None],axis=3)
            bad = (majority ^ ~accept) != target
            if world == 'keep':
                stable = codes, follow
            else:
                _,known = phases(k,kind,cut,cut,lag)
                assert np.array_equal(codes[known==0],stable[0][known==0])
                assert np.array_equal(follow[:,known==0],stable[1][:,known==0])
            if world=='both':
                persistent = codes,follow
            if isinstance(world,int):
                part,counts = phases(k,kind,cut,end,lag)
                assert np.array_equal(codes[counts==0],persistent[0][counts==0])
                assert np.array_equal(follow[:,counts==0],persistent[1][:,counts==0])
                assert np.all(((part>=2)&(part<=5)).sum((1,2))==32)
            else:
                # Baselines use all 32 steps (keep) or the first eight change steps (both).
                part = np.broadcast_to(np.where((world=='keep')|((tick>=cut[:,None,None]) & (tick<cut[:,None,None]+8)),0,6),kind.shape)
            def aggregate(mask):
                return np.column_stack([mask.sum((1,2)),(bad & mask).sum((2,3)).T])
            detail = np.stack([aggregate(part==i) for i in range(len(PHASES))],axis=1)
            rows[key] = detail
            packed = pack(follow.transpose(1,0,2,3).reshape(n,len(METHODS),64))
            for i,w in enumerate(ws):
                f.write(encode([key,w['seed'],y[i,:32-lag].tolist(),codes[i].tolist(),packed[i],detail[i].tolist()])+b'\n')
    return rows


def summarize(rows, seeds):
    idx = 1+METHODS.index('mixed')
    totals = {key:a.sum(0).tolist() for key,a in rows.items()}
    cases = [rows[f'{lag}/{d}'] for lag in DELAYS for d in DURATIONS]
    visible = sum(a[:,4:6].sum(1) for a in cases)
    window = sum(a[:,2:6].sum(1) for a in cases)
    samples = np.random.default_rng(1171).integers(len(seeds),size=(5000,len(seeds)))
    gates,tests = {},{}
    for i,m in enumerate(METHODS,1):
        if m=='mixed':
            continue
        dif = visible[:,idx]-visible[:,i]
        ci = np.quantile(dif[samples].mean(1),[.025,.975]).tolist()
        tests[m] = dict(diff=int(dif.sum()),wins=int((dif<0).sum()),ties=int((dif==0).sum()),ci=ci)
        if m in ('plain','mixed_short','table','latest','bayes'):
            gates['seen/'+m] = ci[1]<0
    def ok(a):
        return bool(a[idx]<=a[1+METHODS.index('plain')])
    gates['window'] = ok(window.sum(0))
    for lag in DELAYS:
        for world in ('keep','both'):
            key = f'{lag}/{world}'
            gates[key] = ok(totals[key][0])
    return dict(totals=totals,seen=visible.sum(0).tolist(),window=window.sum(0).tolist(),
                gates=gates,tests=tests,passed=all(gates.values()) if len(seeds)>1 else None)


def main(dest,pilot):
    guard()
    dest.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    trained = fit()
    seconds = time.perf_counter()-start
    patterns = decisions(trained)
    retro = retrospective(patterns)
    seeds = [218999] if pilot else list(range(219000,219128))
    worlds = [extend(w) for w in env.worlds(seeds)]
    with (dest/'events.jsonl.gz').open('xb') as streamfile, gzip.GzipFile(filename='',mode='wb',fileobj=streamfile,mtime=0) as f:
        for w in worlds:
            f.write(encode(w)+b'\n')
        rows = evaluate(worlds,patterns,trained['locked']['bayes'],f)
    report = summarize(rows,seeds)
    paths = [HERE/name for name in ('PLAN.md','run1171.py','audit.py')]
    paths += [PRIOR/name for name in ('study1170.py','length.py','results/events.jsonl.gz','results/report.json','results/length.json')]
    paths += [(ROOT/name if (ROOT/name).is_file() else ROOT/'github_core'/name) for name in read(PRIOR/'results/report.json')['sources'] if not name.startswith('research/history_1170/')]
    report.update(fit=trained,retro=retro,phases=PHASES,columns=['n',*METHODS],seeds=seeds,
                  sources={p.relative_to(ROOT).as_posix():env.prev.base.twins.prev.sha(p) if p.suffix!='.gz' else hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  train_seconds=seconds,seconds=time.perf_counter()-start,numpy=np.__version__,python=sys.version.split()[0])
    env.write(dest/'report.json',report)
    print('worlds',len(seeds),'criterion',report['passed'])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args()
    main(args.dest,args.pilot)
