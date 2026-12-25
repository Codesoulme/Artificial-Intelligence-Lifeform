"""T1179. Compare two predictions using only previously requested replies."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / 'recovery_1178'
sys.path.insert(0, str(PRIOR))
import run1178 as old
import numpy as np
from journey import Person, Backbone, public_seed, world, record, encode

DUAL = ('gate', 'recent', 'equal')
METHODS = DUAL + ('graph', 'continuous', 'frozen', 'legacy', 'frequency', 'random', 'given')
FIT = PRIOR / 'results/report.json'


def guard():
    old.guard()
    if (HERE/'STOP').exists():
        raise RuntimeError('STOP')


def calibrated(replies, w):
    h = np.full((len(replies), 15), 1/15)
    for row in replies.transpose(1, 0, 2):
        h = old.tick(h, row[:, old.LEFT] == row[:, old.RIGHT], w)
    return h


def prices(anchor, recent, margin, w, mode):
    a, b = old.costs(anchor, w), old.costs(recent, w)
    if mode == 'equal':
        return a+b
    if mode == 'recent':
        return b
    return np.where(margin[:, None] > 0, b, a)


def advance(anchor, recent, margin, w, query, votes):
    visible = np.full((len(anchor), 6), -1, int)
    visible[np.arange(len(anchor))[:, None], query] = votes
    a, b = visible[:, old.LEFT], visible[:, old.RIGHT]
    obs = np.where((a >= 0) & (b >= 0), a == b, -1)
    def likelihood(state):
        p = old.costs(state, w)
        return np.where(obs < 0, 1, np.where(obs == 1, p, 1000000-p))
    # Exactly three observed pairs, each <= 10**6. The integer product fits int64.
    # Equal products must give zero gain even on a half-integer rounding boundary.
    num = likelihood(recent).prod(1, dtype=np.int64)
    den = likelihood(anchor).prod(1, dtype=np.int64)
    gain = np.log1p((num-den)/den)
    margin = np.rint(.875*margin+8*gain).clip(-32, 31).astype(int)
    return old.tick(recent, obs, w), margin


def codes(anchor, recent, margin):
    both = np.rint((np.hstack((anchor, recent))+1)*7.5).astype(int)
    return np.column_stack((both, margin))


def simulate(ws, w, mode):
    labels = np.array([s['reports'] for s in ws])
    order = np.array([s['order'] for s in ws])
    n = len(ws)
    anchor = calibrated(labels[:, :4], w)
    recent = np.full_like(anchor, 1/15)
    margin = np.zeros(n, int)
    q = np.empty((n, 36, 3), int)
    votes = np.empty_like(q)
    history = [codes(anchor, recent, margin)]
    for t in range(36):
        q[:, t] = old.choose(prices(anchor, recent, margin, w, mode), order[:, t])
        votes[:, t] = np.take_along_axis(labels[:, t+4], q[:, t], 1)
        recent, margin = advance(anchor, recent, margin, w, q[:, t], votes[:, t])
        history.append(codes(anchor, recent, margin))
    return q, votes, np.stack(history, axis=1)


def pack(a, b, margin):
    z = int(margin[0])+32
    return old.packed(a)+old.packed(b)+[z//16, z//4 % 4, z % 4, 2]


def unpack(d):
    return old.unpacked(d), old.unpacked(d[30:]), np.array([16*d[60]+4*d[61]+d[62]-32])


def live(s, w, arm, base):
    src = world(s['seed'])
    keys = src['keys']
    loc = [k for k in range(96) if k not in keys][:64]
    person = Person(arm, s['seed'], base)
    trace = []
    def mark(name, **extra):
        trace.append(dict(record(person, src, name), **extra))
    def write(idx, val):
        if idx:
            person.lesson(idx, val)
            assert person.events[-1]['written'], (arm, len(trace), 'write refused')
    mark('birth')
    person.teach_rules([x[:3] for x in src['train']], [x[-1] for x in src['train']])
    mark('rules')
    write(keys[:8], src['values'][:8])
    mark('lesson')
    a = calibrated(np.array([s['reports'][:4]]), w)
    write(loc, pack(a, np.full_like(a, 1/15), [0]))
    mark('calibration')
    for t, (addr, claim) in enumerate(s['messages']):
        guard()
        digits = person.directions(loc).tolist()
        a, b, m = unpack(digits)
        q = old.choose(prices(a, b, m, w, 'gate'), np.array([s['order'][t]]))[0].tolist()
        answers = [s['reports'][t+4][q[0]]]
        if t == 18:
            write(loc[-1:], answers)
            mark('pending', query=q, proposal=[addr, claim])
            digits[-1] = answers[0] = int(person.directions(loc[-1:])[0])
        answers.extend(s['reports'][t+4][j] for j in q[1:])
        b, m = advance(a, b, m, w, np.array([q]), np.array([answers]))
        new = pack(a, b, m)
        edits = {k:v for k,v,u in zip(loc, new, digits) if v != u}
        write(list(edits), list(edits.values()))
        if sum(answers) > 1:
            write([keys[addr]], [claim])
        mark('message'+str(t), query=q, answers=answers)
    write(keys[8:], src['values'][8:])
    mark('continue')
    return trace


def compare(x, draws):
    ci = np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist()
    return dict(diff=int(x.sum()), ci=ci, wins=int((x < 0).sum()), ties=int((x == 0).sum()))


def summarize(rows, n):
    draws = np.random.default_rng(1179).integers(n, size=(5000, n))
    totals = {k:v.sum(0).tolist() for k,v in rows.items()}
    tests = {arm+'/'+m:compare(rows[arm+'/gate'][:,2]-rows[arm+'/'+m][:,2], draws)
             for arm in old.ARMS for m in METHODS[1:]}
    gates = {m:tests['switch/'+m]['ci'][1] < 0 for m in ('graph','recent','frozen','equal','frequency','random')}
    a, b = totals['switch/gate'], totals['switch/graph']
    gates.update(wrong=a[0] < b[0], miss=a[1] < b[1])
    for arm in ('stable','return'):
        gates[arm] = totals[arm+'/gate'][2] <= totals[arm+'/graph'][2]
    return dict(totals=totals, tests=tests, gates=gates, primary={k:v[2] for k,v in totals.items()},
                passed=all(gates.values()) if n > 1 else None)


def main(dest, pilot):
    guard()
    dest.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    fit = json.loads(FIT.read_bytes())['fit']
    w = fit['graph']['weights']
    seeds = [234999] if pilot else list(range(235000, 235128))
    rows, times = {}, {}
    with (dest/'events.jsonl.gz').open('xb') as file, gzip.GzipFile(filename='',fileobj=file,mode='wb',mtime=0) as f:
        for arm in old.ARMS:
            ws = [old.scene(seed, arm) for seed in seeds]
            data = [{} for _ in seeds]
            for m in METHODS:
                guard()
                clock = time.process_time()
                q,v,z = simulate(ws,w,m) if m in DUAL else old.simulate(ws,fit,m)
                times[arm+'/'+m] = time.process_time()-clock
                score = old.score(ws,q,v)
                rows[arm+'/'+m] = score
                for i,event in enumerate(data):
                    event[m] = [q[i].tolist(),v[i].tolist(),score[i].tolist()]
                    if m in ('gate','graph'):
                        event[m].append(z[i].tolist())
            for s,event in zip(ws,data):
                f.write(encode([s,event])+b'\n')
            if arm == 'return':
                base = Backbone(public_seed(seeds[0]))
                demo = {a:live(ws[0],w,a,base if a=='core' else None) for a in ('core','gate_table')}
                old.prev.save(dest/'core.json',demo)
    report = summarize(rows,len(seeds))
    paths = [HERE/p for p in ('PLAN.md','run1179.py','audit.py')]+[PRIOR/'run1178.py',PRIOR/'audit.py',FIT,old.PRIOR/'run1177.py']
    paths += [old.prev.CORE/p for p in ('person.py','journey.py','kernels.py','spora189.py','slow197.py','fast190.py','tape189.py')]
    report.update(seeds=seeds, weights=w, columns=old.COLUMNS, seconds=time.perf_counter()-start, simulation_cpu_seconds=times,
                  python=sys.version.split()[0], numpy=np.__version__, shared=base.size+base.index_size,
                  sources={p.relative_to(old.ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in paths})
    old.prev.save(dest/'report.json',report)
    print('worlds',len(seeds),'comparison checks', report['gates'])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser()
    cli.add_argument('dest',type=Path)
    cli.add_argument('--pilot',action='store_true')
    args = cli.parse_args()
    main(args.dest,args.pilot)
