"""Train through native SPORA T fast writes. No individual state is exported."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'transfer_1198'
sys.path.insert(0, str(OLD))
import run as prior
from temporary import net, fingerprint, OPTIONS, CORE
import fast190

REP = [(0,*tail) for tail in itertools.permutations((1,2,3))]
MAPS = [tuple((x+shift)%4 for x in rep) for rep in REP for shift in range(4)]
assert len(set(MAPS)) == 24


def guard():
    prior.guard()
    if (HERE/'STOP').exists():raise SystemExit('STOP')


def layout(rng, cue):
    a,b = [rng.sample(range(4),4) for _ in range(2)]
    return [[16+a[j],24+b[(j+off)%4],cue] for off in range(4) for j in rng.sample(range(4),4)]


def episode(seed, step, condition):
    rng = random.Random(seed*10000+step)
    words, labels, rules = [], [], []
    for cue in (32,33,34,35):
        qs = layout(rng, cue)[:8]
        axis = rng.randrange(2) if cue==33 else int(cue!=34)
        rule = rng.randrange(8)
        if condition=='single' or cue==32:
            axis,rule = 1,0
        words.append(qs)
        labels.append([1+MAPS[rule][q[axis]%8] for q in qs])
        rules.append([axis,rule])
    source = np.zeros((4,8),int)
    source[:,:4] = 1
    write = source.copy()
    write[0] = 0
    return (np.array(words),source,np.array(labels),write,4,OPTIONS),rules


def hashes():
    files=[HERE/'PLAN.md', HERE/'teach.py', OLD/'run.py', HERE.parent/'inplace_1197/temporary.py',
           *[CORE/f for f in ('spora189.py','tape189.py','fast190.py')]]
    return {p.name:hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in files}


def read_base(path):
    with np.load(path,allow_pickle=False) as file:
        return tuple({k[2:]:file[k] for k in file.files if k.startswith(prefix+'.')} for prefix in 'pmv')


def teach(out, seed, condition, start, end, previous):
    guard()
    fast190.enable()
    out.mkdir(parents=True,exist_ok=False)
    tick=time.perf_counter_ns()
    assert 0<=start<end<=96 and condition in ('single','multi')
    if start:
        p,m,v = read_base(previous/'shared.npz')
        last = json.loads((previous/'train.json').read_bytes())
        assert (last['seed'],last['condition'],last['end'],last['sources'])==(seed,condition,start,hashes())
        assert [fingerprint(x) for x in (p,m,v)]==last['finish']
    else:
        p=net.init(seed)
        m,v=[{k:np.zeros_like(a) for k,a in p.items()} for _ in range(2)]
    initial=[fingerprint(x) for x in (p,m,v)]
    records=[]
    for step in range(start+1,end+1):
        guard()
        batch,rules=episode(seed,step,condition)
        result=net.forward(p,batch,mode='exact',grad=True,tick=guard)
        y=batch[2][:,4:]-1
        correct=(result['scores'][:,4:].argmax(-1)==y).sum(1).tolist()
        norm=net.adam(p,result['grad'],m,v,step,.001)
        assert np.isfinite(result['loss']) and np.isfinite(norm)
        records.append(dict(step=step,rules=rules,words=batch[0].tolist(),labels=batch[2].tolist(),
                            correct=correct,norm=norm,loss=result['loss'],detail=result['details']))
        del result
    finish=[fingerprint(x) for x in (p,m,v)]
    prior.dump(out/'train.json',dict(seed=seed,condition=condition,start=start,end=end,begin=initial,
               finish=finish,records=records,sources=hashes(),python=sys.version.split()[0],numpy=np.__version__))
    # The scratch file contains only the shared offline optimizer and backbone.
    # Neither fast state after an episode nor task-local feedforward deltas enter it.
    np.savez(out/'shared.npz',**{f'{a}.{k}':u for a,d in zip('pmv',(p,m,v)) for k,u in d.items()})
    prior.dump(out/'time.json',dict(ns=time.perf_counter_ns()-tick))
    print(seed,condition,start,end,finish[0][:12],flush=True)


if __name__=='__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('seed',type=int)
    cli.add_argument('condition',choices=('single','multi'))
    cli.add_argument('start',type=int)
    cli.add_argument('end',type=int)
    cli.add_argument('previous',type=Path,nargs='?')
    a=cli.parse_args()
    teach(a.out,a.seed,a.condition,a.start,a.end,a.previous)
