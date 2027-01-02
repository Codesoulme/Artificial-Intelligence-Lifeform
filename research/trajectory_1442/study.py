"""Continuation with independent replay of both the endpoint and the running mean."""
import sys
from pathlib import Path

import numpy as np

from prefix import HERE, SEEDS, save
from equal_1441.study import score, step, STREAMS
from retest_1440.study import (ARMS, LANES, process, ask, materials, read, noise,
                               answers, questions96, candidates)


def replay(state, slots, roles, obs, y, bank, last, mean):
    memory = np.array(state['matrix'])
    cumulative = np.zeros_like(memory)
    for t in range(96):
        for i in LANES:
            indices = slots[[0, 1, 2, 2], i, roles[t, i]]
            step(memory[i], bank, *indices, obs[t, i], y[t][i], 1.)
        cumulative += (memory - cumulative) / (t + 1)
    errors = [float(np.abs(a - b['matrix']).max()) for a, b in
              ((memory, last), (cumulative, mean))]
    assert max(errors) < 1.e-9
    return errors


def run(seed, src, worker, proc):
    doc = read(src / f'{seed}.json.gz')
    assert doc['seed'] == seed and doc['peak_error'] < 1.e-9
    assert doc['weights'] == str(282000 + 1000 * (SEEDS.index(seed) % 2))
    model = read(HERE.parent / 'stateonly_1420/results/fit.json')['models'][doc['weights']]
    bank = np.array(model['bank'])
    packet, truth, code, fresh, both, _ = materials(seed)
    affected, one, two = [np.array(doc[k]) for k in ('affected', 'first', 'second')]
    options, obs = candidates(seed)
    raw = questions96(seed + 14460000, options.reshape(-1, 16, 4), code, 'extra')
    texts = np.asarray(raw).reshape(288, 8, 16)
    extra = seed + 3210000
    r2, x2 = [v[:96, 0] for v in candidates(extra)]
    q2 = np.array(questions96(extra + 14460000, r2, code, 'extra')).reshape(96, 16)
    delta = noise(seed + 5710000)[:96, [0, 2, 0, 2, 0, 2]]
    result = {}
    errors = []
    for j, key in enumerate(ARMS):
        state = doc['record']['states'][-1][j]
        slots = np.array([[[tab[h].index(s) for s in labels[h][:4]] for h in range(3)]
                          for tab, labels in zip(state['names'], code, strict=True)]).transpose(1, 0, 2)
        table = truth.copy()
        if key.startswith(('swap', 'alias')):
            table[LANES, affected, 4+one] = truth[LANES, affected, 4+two]
            if key.startswith('swap'):
                table[LANES, affected, 4+two] = truth[LANES, affected, 4+one]
        x = np.tile(both[:192], (2, 1, 1))
        t, i = np.indices((192, 16))
        x[t+192, i, 4+table[i, fresh[:, :, 0], 4+fresh[:, :, 1]]] ^= 1
        roles = np.tile(fresh, (2, 1, 1))
        expected = answers(table, roles, x)
        assert (expected[:192] != expected[192:]).all()
        query = dict(questions=packet[1]['questions'], observations=x.tolist())
        assert ask(proc, dict(public=model, packet=query)) is True
        context = (slots, roles, x, table, expected, affected)
        base, prior = score(proc, state, *context, None)
        ref = doc['results'][key]
        assert all(v == ref['scores'][k] for k, v in base.items())
        selected = (np.arange(192, 288)[:, None], np.array(doc['record']['picks'])[192:, j], LANES)
        streams = {'retry': (texts[selected], options[selected], obs[selected]), 'random': (q2, r2, x2)}
        assert tuple(streams) == STREAMS
        result[key] = {}
        for name, (q, r, v) in streams.items():
            y = ref[name]
            assert np.array_equal((answers(table, r, v) + delta[:, j]) % 4, y)
            new = ask(worker, dict(public=model, state=state, questions=q.tolist(), x=v.tolist(), y=y))
            assert new['names'] == state['names']
            mean = dict(names=state['names'], matrix=new.pop('average'))
            errors.append(replay(state, slots, r, v, y, bank, new, mean))
            avg = dict(names=state['names'], matrix=((np.array(state['matrix']) + new['matrix']) / 2).tolist())
            rows, _ = score(proc, new, *context, prior)
            for label, snapshot in [('avg', avg), ('trajectory', mean)]:
                choice, _ = score(proc, snapshot, *context, prior, True)
                rows[label] = choice['avg']
            rows['freeze'] = ref['scores'][name]
            result[key][name] = dict(scores=rows, state=new, average=mean['matrix'])
    return dict(seed=seed, results=result, errors=np.max(errors, axis=0).tolist())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    seed = int(sys.argv[1])
    src = Path(sys.argv[2])
    with process(HERE.parent / 'soft_1438/reader.py') as proc, process(HERE / 'worker.py') as worker:
        doc = run(seed, src, worker, proc)
        for child in (proc, worker):
            child.stdin.close()
            assert child.wait(timeout=10) == 0
    save(src, f'end-{seed}.json.gz', doc)
