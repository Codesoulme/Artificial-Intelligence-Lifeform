"""Two disjoint, fixed batches. Only the evaluator has access to held-out labels."""
import argparse
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/'inplace_1197'
sys.path.append(str(PREV))
from temporary import CORE, SITE, OPTIONS, Temporary, cross, fingerprint, graph, native, net

MODES = ('frozen', 'fast', 'inplace', 'joint', 'off', 'sgd', 'table')
STEPS = (0, 1, 2, 4, 5, 8)
VALUES = range(4)
OLD = [[16+i, 24+j, 32] for i in VALUES for j in VALUES]
OLD_Y = [q[1]-24 for q in OLD]
PERMS = list(itertools.permutations(VALUES))
NOVEL = PERMS[1:]
random.Random(1198).shuffle(NOVEL)


def guard():
    if any((p/'STOP').exists() for p in (HERE, PREV, HERE.parent, HERE.parents[1], CORE)):
        raise SystemExit('STOP')


def dump(path, obj):
    raw = (json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',', ':'))+'\n').encode()
    with path.open('xb') as handle:
        handle.write(gzip.compress(raw, mtime=0) if path.suffix == '.gz' else raw)


def gradients(pred, tensors, labels):
    loss = cross(pred, np.array(labels))
    loss.backward()
    grads = {k:v.g if v.g is not None else np.zeros_like(v.v) for k,v in tensors.items()}
    return float(loss.v), grads


def train(seed):
    p = net.init(seed)
    m, v = [{k:np.zeros_like(a) for k,a in p.items()} for _ in range(2)]
    curve = []
    for step in range(1, 17):
        guard()
        z, tensors = graph(p, OLD, track=p)
        loss, grads = gradients(z, tensors, OLD_Y)
        norm = net.adam(p, grads, m, v, step, .001)
        curve.append([step, loss, norm, int((z.v.argmax(1)==OLD_Y).sum())])
    for a in p.values():
        a.flags.writeable = False
    return p, curve


def world(batch, i):
    seed = 276100+1000*batch+i
    rng = random.Random(seed)
    a, b = [rng.sample(list(VALUES), 4) for _ in range(2)]
    def stripe(offset):
        return [[16+a[j], 24+b[(j+offset)%4], 33] for j in rng.sample(list(VALUES), 4)]
    teach, test = stripe(0)+stripe(1), stripe(2)+stripe(3)
    assert len(set(map(tuple, teach+test))) == 16
    axis, perm = i%2, NOVEL[8*batch+i//2]
    def answer(q):
        return perm[q[axis] % 8]
    return dict(seed=seed, axis=axis, perm=perm, teach=teach, feedback=list(map(answer,teach)),
                test=test, labels=list(map(answer,test)))


def evidence(seen, questions):
    hypotheses = [(axis,p) for axis in (0,1) for p in PERMS if all(p[q[axis]%8]==y for q,y in seen)]
    assert hypotheses
    return [len({p[q[a]%8] for a,p in hypotheses}) for q in questions]


def write_fast(p, state, question, target):
    one = np.ones((1,1), int)
    batch = np.array([[question]]), one, one*(target+1), one, 1, OPTIONS
    return net.forward(p, batch, state=state, mode='exact')['state']


class Network:
    def __init__(self, mode, base):
        self.mode = mode
        self.p = {k:v.copy() for k,v in base.items()} if mode == 'sgd' else base
        self.state = net.start(base, 1) if mode in ('fast', 'joint', 'off') else None
        self.temp = Temporary(base, 0. if mode == 'off' else .002) if mode in ('inplace','joint','off') else None
        self.pending = None
        self.storage = (sum(a.nbytes for a in self.state.values()) if self.state else 0)
        self.storage += self.temp.delta.nbytes if self.temp else 0
        self.storage += sum(a.nbytes for a in self.p.values()) if mode == 'sgd' else 0

    def weights(self):
        return self.temp.weights() if self.temp else self.p

    def predict(self, q):
        assert self.pending is None
        if self.temp:
            score = self.temp.predict(q, self.state)
            tape = None
        else:
            tape = graph(self.p, [q], self.state, self.p if self.mode=='sgd' else ())
            score = tape[0].v[0].copy()
        self.pending = q.copy(), tape
        return score.tolist()

    def receive(self, target):
        q, tape = self.pending
        self.pending = None
        if self.state is not None:
            self.state = write_fast(self.weights(), self.state, q, target)
        if self.temp:
            self.temp.receive(target)
            if self.mode == 'off':
                assert not self.temp.delta.any()
        if self.mode == 'sgd':
            _, grads = gradients(*tape, [target])
            norm = np.sqrt(sum(float(np.vdot(g,g)) for g in grads.values()))
            assert np.isfinite(norm) and norm > 0
            for k, a in self.p.items():
                a -= .002*grads[k]/norm

    def read(self, questions):
        assert self.pending is None
        state = None if self.state is None else {k:np.broadcast_to(v,(len(questions),*v.shape[1:])) for k,v in self.state.items()}
        scores = graph(self.weights(), questions, state)[0].v
        return scores.tolist()

    def mark(self):
        change = float(np.linalg.norm(self.temp.delta)) if self.temp else 0.
        return dict(delta=change, down=fingerprint({SITE:self.weights()[SITE]}), fast=fingerprint(self.state or {}))

    def close(self):
        assert self.pending is None
        if self.temp:
            self.temp.__exit__(None,None,None)
            assert not self.temp.delta.any()
        if self.state:
            for v in self.state.values():
                v.fill(0)
        if self.mode == 'sgd':
            for v in self.p.values():
                v.fill(0)


class GateTable:
    """An explicit stronger prior. Invalid axes are discarded on conflict."""
    def __init__(self):
        self.old = np.array(OLD_Y,dtype=np.int8).reshape(4,4)
        self.slots = np.full((2,4),-1,np.int8)
        self.valid = np.ones(2,bool)
        self.storage = self.slots.nbytes+self.valid.nbytes
        self.pending = None

    def value(self,q):
        if q[2] == 32:
            return int(self.old[q[0]-16,q[1]-24])
        answers = {int(self.slots[i,q[i]%8]) for i in (0,1) if self.valid[i]}
        return answers.pop() if len(answers)==1 else -1

    def predict(self,q):
        assert self.pending is None
        self.pending = q.copy()
        return self.value(q)

    def receive(self,target):
        for i in (0,1):
            k = self.pending[i]%8
            if self.slots[i,k] not in (-1,target):
                self.valid[i] = False
            self.slots[i,k] = target
        self.pending = None

    def read(self, questions):return list(map(self.value,questions))
    def mark(self):return dict(table=self.slots.tolist(),valid=self.valid.tolist())
    def close(self):self.slots.fill(-1)


def session(mode, base, teach, feedback, test):
    learner = GateTable() if mode == 'table' else Network(mode,base)
    snapshots, stream, times = [], [], []
    try:
        for t in range(9):
            guard()
            if t in STEPS:
                begin = time.perf_counter_ns()
                scores = learner.read(test+OLD)
                elapsed = time.perf_counter_ns()-begin
                snapshots.append(dict(n=t,new=scores[:8],old=scores[8:],state=learner.mark()))
                times.append(['test',t,elapsed])
            if t == 8:break
            begin = time.perf_counter_ns()
            score = learner.predict(teach[t])
            middle = time.perf_counter_ns()
            target = feedback[t]
            learner.receive(target)
            end = time.perf_counter_ns()
            times.append(['event',t,middle-begin,end-middle])
            stream.append(dict(prediction=score,receipt=target,state=learner.mark()))
    finally:
        learner.close()
    return dict(snapshots=snapshots,stream=stream,bytes=learner.storage),times


def run(out, batch, shard):
    guard()
    out.mkdir(parents=True,exist_ok=False)
    seed = 276000+batch*1000
    begin = time.perf_counter_ns()
    p, curve = train(seed)
    times = dict(train=time.perf_counter_ns()-begin, cases={})
    initial = fingerprint(p)
    paths = [HERE/'PLAN.md', HERE/'run.py', HERE/'score.py', PREV/'temporary.py',CORE/'spora189.py',CORE/'tape189.py']
    sources = {f.name:hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for f in paths}
    result = dict(seed=seed,initial=initial,curve=curve,cases=[],sources=sources,python=sys.version.split()[0],numpy=np.__version__)
    for i in range(shard*8,shard*8+8):
        env = world(batch,i)
        scores, timings = {}, {}
        for mode in MODES:
            record, elapsed = session(mode,p,env['teach'],env['feedback'],env['test'])
            scores[mode] = record
            timings[mode] = elapsed
            assert fingerprint(p)==initial
        assert scores['off']['stream']==scores['fast']['stream']
        assert scores['off']['snapshots']==scores['fast']['snapshots']
        assert scores['joint']['stream'][0]['state']['fast']==scores['fast']['stream'][0]['state']['fast']
        for mode in MODES[:-1]:
            assert scores[mode]['snapshots'][0]['new']==scores['frozen']['snapshots'][0]['new']
            assert scores[mode]['stream'][0]['prediction']==native(p,env['teach'][0]).tolist()
        env['possibilities'] = [evidence(list(zip(env['teach'][:n],env['feedback'][:n])),env['test']) for n in STEPS]
        assert env['possibilities'][-1]==[1]*8
        result['cases'].append(dict(world=env,results=scores))
        times['cases'][env['seed']] = timings
        print(env['seed'],flush=True)
    dump(out/'trace.json.gz',result)
    dump(out/'time.json',times)


if __name__ == '__main__':
    if not __debug__:raise SystemExit('enable assertions')
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path)
    cli.add_argument('batch',type=int,choices=(0,1))
    cli.add_argument('shard',type=int,choices=(0,1))
    a=cli.parse_args()
    run(a.out,a.batch,a.shard)
