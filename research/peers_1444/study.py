"""Replay T1442 artifacts with a feedback-only repair process and a separate reader."""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from trajectory_1442.prefix import SEEDS, save
from retest_1440.study import (ask, read, ARMS, LANES, candidates, answers, materials,
                               questions96, noise, test, ordered)


def worker(mode):
    return subprocess.Popen([sys.executable, '-I', '-B', str(HERE/'repair.py'), mode],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def audit(old_addr, addr, r, x, y, slots, output):
    mismatch = answers(old_addr, r, x) != y
    skip = np.zeros((3, 96, 16), dtype=bool)
    for lane in LANES:
        rooms = r[:, lane, 0]
        for t in range(96):
            other = [u for u in range(max(t-8,0), min(t+9,96)) if rooms[u]!=rooms[t]]
            skip[1,t,lane] = len(other)>=4 and 2*mismatch[other,lane].sum()>=len(other)
        for a in range(4):
            positions = np.flatnonzero(rooms==a)
            for k, pos in enumerate(positions):
                skip[2,pos,lane] = skip[1,positions[k-len(positions)//2],lane]
    assert np.array_equal(skip, output['discard'])
    # Brute-force each counterfactual in true role order, then map back to local slots.
    counts = np.zeros((3, 16, 4, 8, 3, 4), dtype=int)
    old = answers(addr, r, x)
    for room in range(4):
        for k in range(8):
            local_room = slots[0, :, room]
            local_item = slots[2 if k < 4 else 1, :, k % 4] + 4*(k >= 4)
            trial = addr.copy()
            for value in range(4):
                trial[:, room, k] = value
                pred = answers(trial, r, x)
                for h, mask in enumerate(skip):
                    change = np.where(mask, 0, (pred == y).astype(int) - (old == y))
                    counts[h, LANES, local_room, local_item, :, value] = change.reshape(3, 32, 16).sum(1).T
    assert np.array_equal(counts, output['gain'])
    for method, decisions in output['decisions'].items():
        votes = counts[('windows','peers','rotated').index(method)]
        select = np.full((16, 4, 8), -1)
        for key in np.ndindex(select.shape):
            eligible = []
            for v, pieces in enumerate(votes[key].T):
                total = sum(pieces)
                if total >= 2 and sorted(pieces)[1] > 0:
                    eligible.append((total, v))
            eligible.sort(reverse=True)
            if eligible and (len(eligible) == 1 or eligible[0][0] > eligible[1][0]):
                select[key] = eligible[0][1]
        assert np.array_equal(select, decisions)


def run(seed, src, vote, reader):
    previous = read(ROOT/'repair_1443/results'/f'{seed}.json.gz')
    pre, end = [read(src/f'{part}{seed}.json.gz') for part in ('', 'end-')]
    assert pre['seed'] == end['seed'] == seed and seed in SEEDS
    model = read(ROOT/'stateonly_1420/results/fit.json')['models'][pre['weights']]
    packet, truth, code, fresh, both, _ = materials(seed)
    affected, one, two = [np.array(pre[k]) for k in ('affected','first','second')]
    options, obs = candidates(seed)
    raw = questions96(seed + 14460000, options.reshape(-1, 16, 4), code, 'extra')
    texts = np.array(raw).reshape(288, 8, 16)
    extra = seed + 3210000
    r2, x2 = [v[:96, 0] for v in candidates(extra)]
    q2 = np.array(questions96(extra+14460000, r2, code, 'extra')).reshape(96, 16)
    delta = noise(seed+5710000)[:96, [0, 2, 0, 2, 0, 2]]
    result = {}
    for j, arm in enumerate(ARMS):
        state = pre['record']['states'][-1][j]
        slots = np.array([[[tab[h].index(s) for s in names[h][:4]] for h in range(3)]
                          for tab, names in zip(state['names'], code, strict=True)]).transpose(1, 0, 2)
        table = truth.copy()
        if arm.startswith(('swap','alias')):
            table[LANES, affected, 4+one] = truth[LANES, affected, 4+two]
            if arm.startswith('swap'):
                table[LANES, affected, 4+two] = truth[LANES, affected, 4+one]
        x = np.tile(both[:192], (2, 1, 1))
        t, i = np.indices((192, 16))
        x[t+192, i, 4+table[i, fresh[:,:,0], 4+fresh[:,:,1]]] ^= 1
        roles = np.tile(fresh, (2, 1, 1))
        expected = answers(table, roles, x)
        assert (expected[:192] != expected[192:]).all()
        query = dict(questions=packet[1]['questions'], observations=x.tolist())
        assert ask(reader, dict(public=model, packet=query)) is True
        selected = (np.arange(192, 288)[:, None], np.array(pre['record']['picks'])[192:, j], LANES)
        streams = dict(retry=(texts[selected], options[selected], obs[selected]), random=(q2, r2, x2))
        result[arm] = {}
        for stream, (q, r, values) in streams.items():
            ref = end['results'][arm][stream]
            new = ref['state']
            assert state['names'] == new['names']
            mean = (np.array(state['matrix']) + new['matrix']) / 2
            average = dict(names=state['names'], matrix=mean.tolist())
            feedback = np.array(pre['results'][arm][stream])
            assert np.array_equal(feedback, (answers(table, r, values) + delta[:, j]) % 4)
            output = ask(vote, dict(public=model, state=average, old=state, questions=q.tolist(),
                                    obs=values.tolist(), reply=feedback.tolist()))
            assert set(output['decisions']) == {'windows','peers','rotated'}
            prior_run = previous['results'][arm][stream]
            assert output['gain'][0] == prior_run['evidence']['gain'][0]
            assert output['decisions']['windows'] == prior_run['evidence']['decisions']['windows']
            addresses = {k:(np.array(model['bank']) @ s['matrix']).argmax(-1).reshape(16, 4, 8)
                         for k, s in [('old',state),('last',new),('avg',average)]}
            for name, dec in output['decisions'].items():
                addresses[name] = np.where(np.array(dec) < 0, addresses['avg'], dec)
            canonical = {k:ordered(v.reshape(16, 4, 2, 4), slots).reshape(16, 4, 8)
                         for k, v in addresses.items()}
            base = canonical['avg']
            audit(canonical['old'], base, r, values, feedback, slots, output)
            pred = ask(reader, dict(names=state['names'], addresses={k:v.tolist() for k,v in addresses.items()}))
            scores = {}
            prior = None
            for name, addr in canonical.items():
                row, prior = test(addr.reshape(16, 4, 2, 4), np.array(pred[name]), roles, x,
                                  table, expected, affected, prior)
                if name == 'old':
                    assert row == pre['results'][arm]['scores']['last']
                if name in ('last', 'avg'):
                    assert row == ref['scores'][name]
                    if name == 'avg':
                        _, start = test(addr.reshape(16,4,2,4), np.array(pred[name]), roles, x, table, expected, affected, None)
                if name in output['decisions']:
                    wrong = base != table
                    fixed = wrong & (addr == table)
                    damaged = ~wrong & (addr != base)
                    row.update(fixed=int(fixed.sum()), damaged=int(damaged.sum()),
                               other=int((wrong & (addr != base) & (addr != table)).sum()),
                               missed=int((wrong & (addr == base)).sum()),
                               agreed=int((fixed & (canonical['last'] == canonical['old'])).sum()))
                    assert row['bad'] == scores['avg']['bad'] + row['damaged'] - row['fixed']
                    relative, _ = test(addr.reshape(16,4,2,4), np.array(pred[name]), roles, x, table, expected, affected, start)
                    row.update(vs_gain=relative['gain'], vs_loss=relative['loss'])
                if name in ('old','last','avg','windows'):
                    assert row == prior_run['scores'][name]
                if name in ('peers','rotated'):
                    removed = np.array(output['discard'][1 if name=='peers' else 2])
                    noisy = delta[:,j] != 0
                    row.update(tp=int((removed & noisy).sum()), fp=int((removed & ~noisy).sum()),
                               fn=int((~removed & noisy).sum()), tn=int((~removed & ~noisy).sum()))
                scores[name] = row
            result[arm][stream] = dict(scores=scores, evidence=output)
    return dict(seed=seed, results=result)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    seed = int(sys.argv[1])
    with worker('vote') as vote, worker('read') as reader:
        doc = run(seed, ROOT/'trajectory_1442/results', vote, reader)
        for child in (vote, reader):
            child.stdin.close()
            assert child.wait(timeout=10) == 0
    save(Path(sys.argv[2]), f'{seed}.json.gz', doc)
