"""T1162. Run from any working directory with Python and NumPy, without -O."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = ROOT / 'core' / 'journey'
if not CORE.is_dir():
    CORE = ROOT / 'github_core' / 'core' / 'journey'
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
if os.name == 'nt':
    import ctypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    handle = ctypes.c_void_p(-1)
    if not kernel.SetPriorityClass(handle, 0x4000):
        raise ctypes.WinError(ctypes.get_last_error())
    if (os.cpu_count() or 1) >= 6 and not kernel.SetProcessAffinityMask(handle, 32):
        raise ctypes.WinError(ctypes.get_last_error())
sys.path.insert(0, str(CORE))
import numpy as np
from journey import Backbone, Person, digest, encode, public_seed, record, world
from demo import put

CASES = ('normal', 'independent', 'correlated', 'repeat', 'reversal')
ARMS = dict(weighted='core', majority='core', hold='core', gate_table='gate_table',
            table='table', online='online', frozen='frozen')


def guard(path):
    lead = Path(os.environ.get('SPORA_LEAD', ROOT.parent / 'research/core_v01/lead'))
    bases = {ROOT, ROOT.parent, HERE, path, lead, lead.parent, lead.parent.parent,
             Path.cwd(), lead/'research', lead/'research'/HERE.name, path.parent}
    if any((d/'STOP').exists() for d in bases):
        raise RuntimeError('stop marker')
    if shutil.disk_usage(path).free < 2**30:
        raise RuntimeError('disk')
    if os.name == 'nt':
        memory = (ctypes.c_ulonglong * 8)()
        memory[0] = 64
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(memory)) or memory[2] < 3*2**30:
            raise RuntimeError('memory')
        info = (ctypes.c_ulonglong * 10)()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(info), 80):
            raise OSError('memory measurement')
        if info[1] > 192*2**20:
            raise RuntimeError('working set')
        return info[1]
    return None


def load(path):
    return json.loads(path.read_bytes())


def schedule(seed, case):
    scene = world(seed)
    rng = np.random.default_rng(900000 + seed)
    order = rng.permutation(3).tolist()
    others = sorted(set(range(96)) - set(scene['keys']))
    calibration, messages, key = [], [], []
    for i in range(16):
        if i < 8:
            address = others[i]
            correct = int(rng.integers(4))
            alternative = (correct + 1) % 4
        else:
            j = (i-8)//2
            address = scene['keys'][j]
            old = scene['values'][j]
            correct = (old + i%2) % 4
            alternative = (old + (2 if i%2 == 0 else 0)) % 4
        u, v, w = rng.random(3)
        bad = [u < .05, v < .65, w < .65]
        if case == 'normal':
            bad = [False]*3
        if case in ('correlated', 'reversal'):
            bad[2] = bad[1]
        if case == 'reversal' and i >= 12:
            bad[0], bad[1] = bad[1], bad[0]
        replies = [[order[k], int(alternative if bad[k] else correct)] for k in range(3)]
        if case == 'repeat':
            replies[2] = replies[1].copy()
        rng.shuffle(replies)
        if i < 8:
            calibration.append([address, replies, correct])
        else:
            messages.append([address, alternative if i%2 == 0 else correct, replies])
            key.append(correct)
    # Only classroom labels go to the workers. No condition, target key or novel labels.
    first = dict(seed=seed, train=scene['train'], questions=[r[:3] for r in scene['novel']],
                 keys=scene['keys'], lesson=scene['values'][:8], calibration=calibration,
                 messages=messages[:4])
    last = dict(seed=seed, keys=scene['keys'], questions=first['questions'],
                train_questions=[r[:3] for r in scene['train']], lesson=scene['values'][8:],
                messages=messages[4:])
    return first, last, key


def unique(packets):
    seen = {}
    for s, value in packets:
        if s not in range(3) or value not in range(4) or seen.setdefault(s, value) != value:
            raise ValueError('invalid or inconsistent receipt')
    return seen


class Individual:
    def __init__(self, method, seed, saved=None):
        self.method = method
        arm = ARMS[method]
        base = Backbone(public_seed(seed)) if arm in ('core', 'frozen') else None
        self.counts = np.zeros((3, 2), dtype=np.int32)
        if saved is None:
            self.person = Person(arm, seed, base)
        else:
            state = saved['state']
            if saved['sha256'] != digest(state) or state['method'] != method or state['version'] != 2:
                raise ValueError('inconsistent individual')
            self.person = Person.restore(state['person'], state['person_sha'], arm, seed, base)
            self.counts[:] = state['counts']
            if (self.counts < 0).any() or (self.counts.sum(1) > 8).any() or self.state() != state:
                raise ValueError('invalid source counts')

    def state(self):
        p = self.person.state()
        return dict(version=2, method=self.method, person=p, person_sha=digest(p), counts=self.counts.tolist())

    def calibrate(self, address, packets, truth):
        for s, value in unique(packets).items():
            self.counts[s, int(value != truth)] += 1
        self.person.events.append(dict(action='calibrate', address=address, packets=packets, truth=truth,
                                       counts=self.counts.tolist()))

    def notice(self, address, claim, ask):
        p = self.person
        prior = int(p.directions([address])[0])
        packets = [ask(i) for i in range(3)] if prior != claim else []
        balance = 0.
        for s, value in unique(packets).items():
            good, wrong = self.counts[s].tolist()
            weight = 1 if self.method == 'majority' else (1+good)/(2+good+wrong)
            balance += weight if value == claim else -weight
        written = False
        if balance > 1e-10 and self.method != 'hold':
            written = p.teach_places([address], [claim])
        p.events.append(dict(action='check', address=address, claim=claim, prior=prior,
                             packets=packets, written=written))


def phase(obj, data, cold):
    p = obj.person
    keys = data['keys']
    train = data['train_questions'] if cold else [r[:3] for r in data['train']]
    scene = dict(keys=keys, train=[r+[0] for r in train], novel=[r+[0] for r in data['questions']])
    trace = []

    def mark(name):
        row = record(p, scene, name)
        row['counts'] = obj.counts.tolist()
        trace.append(row)

    if cold:
        mark('restore')
    else:
        mark('birth')
        p.teach_rules(train, [r[-1] for r in data['train']])
        mark('rules')
        p.lesson(keys[:8], data['lesson'])
        mark('directions')
        for item in data['calibration']:
            obj.calibrate(*item)
        mark('calibrated')
    for j, (address, claim, packets) in enumerate(data['messages']):
        obj.notice(address, claim, packets.__getitem__)
        mark('message'+str(j+4*cold))
    if cold:
        p.lesson(keys[8:], data['lesson'])
        mark('continue')
    return trace


def worker(out, part):
    guard(out)
    jobs = load(out / (part+'.input.json'))
    cold = part == 'after'
    saved = load(out/'snapshot.json') if cold else {}
    rows, snaps = {}, {}
    for index, data in enumerate(jobs):
        for method in ARMS:
            guard(out)
            tag = f'{index}-{method}'
            start, cpu = time.perf_counter_ns(), time.process_time_ns()
            obj = Individual(method, data['seed'], saved[tag] if cold else None)
            trace = phase(obj, data, cold)
            state = obj.state()
            if not cold:
                snaps[tag] = dict(state=state, sha256=digest(state))
            b = obj.person.backbone
            rows[tag] = dict(trace=trace, shared_bytes=b.size+b.index_size if b else 0,
                             cpu_ns=time.process_time_ns()-cpu, wall_ns=time.perf_counter_ns()-start)
    if not cold:
        put(out/'snapshot.json', snaps)
    put(out/(part+'.json'), dict(pid=os.getpid(), ppid=os.getppid(), rows=rows, peak_pre_save=guard(out), cpu=time.process_time()))


def audit(out, seed, cases):
    from fractions import Fraction
    a, b, snaps = [load(out/(part+'.json')) for part in ('before','after','snapshot')]
    assert a['pid'] != b['pid']
    schedules = [schedule(seed, c) for c in cases]
    assert [s[0] for s in schedules] == load(out/'before.input.json')
    assert [s[1] for s in schedules] == load(out/'after.input.json')
    assert len(a['rows']) == len(b['rows']) == len(snaps) == len(cases)*len(ARMS)
    scene = world(seed)
    rules = [r[-1] for r in scene['train']+scene['novel']]
    assert len(set(tuple(r[:3]) for r in scene['train']+scene['novel'])) == 128
    results = {}
    for index, (first, last, truth) in enumerate(schedules):
        keys = first['keys']
        assert not set(keys).intersection(r[0] for r in first['calibration'])
        for method in ARMS:
            guard(out)
            tag = f'{index}-{method}'
            x, y = a['rows'][tag], b['rows'][tag]
            t, u = x['trace'], y['trace']
            obj = Individual(method, seed)
            assert phase(obj, first, False) == t
            assert t[3]['state']['places'] == t[2]['state']['places']
            assert all(stage['state']['gate'] == t[1]['state']['gate'] for stage in t[2:]+u)
            assert all(stage['sha256'] == digest(stage['state']) for stage in t+u)
            assert obj.state() == snaps[tag]['state'] and digest(obj.state()) == snaps[tag]['sha256']
            assert phase(obj, last, True) == u
            assert dict(t[-1], step='restore') == u[0]
            bad = {**snaps[tag], 'state':dict(snaps[tag]['state'], counts=[[99,0]]*3)}
            try:
                Individual(method, seed, bad)
            except ValueError:
                pass
            else:
                raise AssertionError('accepted damaged counts')
            count = [[0,0] for _ in range(3)]
            for event, (addr, packets, label) in zip(t[3]['state']['events'][2:], first['calibration'], strict=True):
                for s, answer in dict(packets).items():
                    count[s][int(answer != label)] += 1
                assert event == dict(action='calibrate', address=addr, packets=packets, truth=label, counts=count)
            steps = t[4:]+u[1:-1]
            wrong = missed = checks = damaged = duplicates = 0
            prev = t[3]
            errors = []
            for i, (row, msg, expected) in enumerate(zip(steps, first['messages']+last['messages'], truth, strict=True)):
                addr, claim, replies = msg
                e = row['state']['events'][-1]
                prior = prev['places'][i//2]
                packets = replies if prior != claim else []
                checks += len(packets)
                duplicates += len(packets)-len(dict(packets))
                votes = {s:Fraction(1) if method == 'majority' else Fraction(1+count[s][0],2+sum(count[s])) for s in dict(packets)}
                accept = sum(votes[s] for s,v in dict(packets).items() if v == claim)*2 > sum(votes.values())
                assert row['counts'] == count and e == dict(action='check', address=addr, claim=claim, prior=prior,
                    packets=packets, written=accept and method not in ('hold','frozen'))
                changed = [n for n,(r,l) in enumerate(zip(prev['state']['places'], row['state']['places'])) if r != l]
                if ARMS[method] == 'core':
                    assert changed == ([addr] if e['written'] else [])
                assert row['state']['gate'] == t[1]['state']['gate']
                false_write = int(claim != expected and e['written'])
                miss = int(claim == expected and row['places'][i//2] != expected)
                wrong += false_write
                missed += miss
                damaged += sum(t[2]['places'][k] == scene['values'][k] != row['places'][k] for k in range(4,8))
                if false_write or miss:
                    errors.append([i, false_write, miss])
                prev = row
            final = u[-1]
            novel = sum(a == b for a,b in zip(t[1]['rules'][96:], rules[96:]))
            loss = sum(r == v != z for r,v,z in zip(t[1]['rules'], rules, final['rules']))
            assert final['counts'] == count
            assert all(v['rules'] == t[1]['rules'] for v in t[2:]+u)
            for j, row in enumerate(steps):
                if ARMS[method]=='core':
                    assert all(row['places'][k] == (steps[j-1] if j else t[3])['places'][k] for k in range(8) if k != j//2)
            if ARMS[method]=='core':
                assert final['places'][:8] == steps[-1]['places'][:8]
            obj.person.events.clear()
            assert obj.person.transitions([r[:3] for r in scene['train']+scene['novel']]).tolist() == final['rules']
            assert obj.person.directions(keys).tolist() == final['places']
            results[cases[index]+'/'+method] = dict(novel=novel, skill=sum(z == v for z,v in zip(t[2]['places'][:8],first['lesson'])),
                wrong=wrong, missed=missed, damaged=damaged, rule_loss=loss, checks=checks, duplicates=duplicates,
                restart=1, continued=sum(z == v for z,v in zip(final['places'][8:], last['lesson'])),
                end_missed=sum(final['places'][k] != truth[2*k+1] for k in range(4)),
                end_lost=sum(t[2]['places'][k] == scene['values'][k] != final['places'][k] for k in range(4,8)),
                params=t[0]['parameter_bytes']+obj.counts.nbytes, shared=x['shared_bytes'], snapshot=len(encode(snaps[tag])),
                cpu_ns=x['cpu_ns']+y['cpu_ns'], wall_ns=x['wall_ns']+y['wall_ns'], errors=errors)
    return results


def run(out, pilot, one=None):
    start, cpu = time.perf_counter(), time.process_time()
    out.mkdir(exist_ok=False, parents=True)
    guard(out)
    if pilot:
        for name, noisy in [('sample',False),('failure',True)]:
            src = CORE/name
            old = load(src/'snapshot.json')['snapshots']['table']
            assert Person.restore(old['state'],old['sha256'],'table',old['state']['seed'],None).state() == old['state']
        subprocess.run([sys.executable,'-B',str(CORE/'demo.py'),str(out/'legacy'),'112803'],check=True)
    cases = CASES
    all_rows, procs = {}, []
    for seed in ([one] if one else [116200] if pilot else range(116201,116213)):
        dest = out/str(seed)
        dest.mkdir()
        guard(dest)
        jobs = [schedule(seed,c) for c in cases]
        for i, part in enumerate(('before','after')):
            put(dest/(part+'.input.json'), [s[i] for s in jobs])
            proc = subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),str(dest),'--part',part])
            try:
                if proc.wait(timeout=60):
                    raise RuntimeError(part)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            result = load(dest/(part+'.json'))
            assert proc.pid in (result['pid'], result['ppid'])
            procs.append([seed, part, proc.pid, result['pid'], result['ppid'], result['cpu'], result['peak_pre_save']])
            del result
        rows = audit(dest, seed, cases)
        all_rows[str(seed)] = rows
        print(seed, [(c,rows[c+'/weighted']['wrong'],rows[c+'/weighted']['missed']) for c in cases],flush=True)
    totals = {k:{f:sum(d[k][f] for d in all_rows.values()) for f in rows[k] if f != 'errors'} for k in rows}
    put(out/'report.json',dict(totals=totals, rows=all_rows, processes=procs, wall=time.perf_counter()-start,
        parent_cpu=time.process_time()-cpu, peak=guard(out), python=sys.version.split()[0],numpy=np.__version__,
        source={p.name:hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in [Path(__file__),HERE/'PLAN.md',*CORE.glob('*.py')] if p.name!='stage.py'}))


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser()
    cli.add_argument('output',type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--seed',type=int,choices=range(116201,116213))
    group.add_argument('--pilot',action='store_true')
    group.add_argument('--part',choices=('before','after'))
    group.add_argument('--audit',action='store_true')
    args = cli.parse_args()
    out = args.output.resolve()
    if args.part:
        worker(out,args.part)
    elif args.audit:
        report = load(out/'report.json')
        expected = [116200] if set(report['rows']) == {'116200'} else list(range(116201,116213))
        if len(report['rows']) == 1:
            expected = [int(next(iter(report['rows'])))]
            assert 116200 <= expected[0] <= 116212
        assert set(report['rows']) == set(map(str,expected))
        assert report['totals'] == {k:{f:sum(d[k][f] for d in report['rows'].values())
            for f in row if f != 'errors'} for k,row in report['rows'][str(expected[0])].items()}
        assert len(report['processes']) == 2*len(expected)
        for i, (seed, rows) in enumerate(report['rows'].items()):
            for j,part in enumerate(('before','after')):
                rec = load(out/seed/(part+'.json'))
                num,phase_name,launcher,worker_pid,ppid,seconds,peak = report['processes'][2*i+j]
                assert (num,phase_name) == (int(seed),part) and launcher in (worker_pid,ppid)
                assert [worker_pid,ppid,seconds,peak] == [rec[k] for k in ('pid','ppid','cpu','peak_pre_save')]
            assert audit(out/seed,int(seed),CASES) == rows
        print('Replay OK',len(report['rows']))
    else:
        run(out,args.pilot,args.seed)
