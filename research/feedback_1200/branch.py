"""T1200. Four mutually exclusive outcomes of a single event on the same SPORA T."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns as clock

import numpy as np

HERE = Path(__file__).resolve().parent
EPISODES = HERE.parent/'episodes_1199'
sys.path.insert(0, str(EPISODES))
from teach import prior, net, fingerprint, guard, hashes, read_base, OPTIONS


def stop():
    guard()
    if (HERE/'STOP').exists():
        raise SystemExit('STOP')


def verify(p, state, questions, scores):
    # Read the same state in a single sequence rather than one row per query.
    zero = np.zeros((1, len(questions)), int)
    def predict(dummy):
        batch = np.array([questions]), zero, zero+dummy, zero, 0, OPTIONS
        return net.forward(p, batch, state=state, mode='off')['scores'][0]
    z = predict(1)
    assert z.tobytes() == predict(4).tobytes()
    difference = float(np.max(np.abs(z - np.asarray(scores))))
    assert difference <= 1e-4 and np.array_equal(z.argmax(-1), np.argmax(scores, axis=-1))
    return difference


def sample(p, questions, index):
    q = questions[index]
    init = prior.Network('fast', p)
    try:
        initial = init.mark()
        baseline = init.read(questions)
        assert initial == init.mark()
        ref = prior.native(p, q)
        deviation = verify(p, init.state, questions, baseline)
        size = init.storage
    finally:
        init.close()
    rows, times = [], []
    for receipt in range(4):
        stop()
        learner = prior.Network('fast', p)
        try:
            assert learner.mark() == initial
            t0 = clock()
            first = learner.predict(q)
            t1 = clock()
            assert first == ref.tolist() and learner.mark() == initial
            assert np.argmax(first) == np.argmax(baseline[index])
            assert np.max(np.abs(np.asarray(first)-baseline[index])) <= 1e-4
            t2 = clock()
            learner.receive(receipt)
            t3 = clock()
            mark = learner.mark()
            t4 = clock()
            scores = learner.read(questions)
            t5 = clock()
            err = verify(p, learner.state, questions, scores)
            assert learner.mark() == mark and mark['down'] == initial['down']
            rows.append(dict(receipt=receipt, first=first, after=mark, scores=scores, deviation=err))
            times.append([t1-t0, t3-t2, t5-t4])
        finally:
            learner.close()
            assert all(not a.any() for a in learner.state.values())
    return dict(index=index, question=q, initial=initial, baseline=baseline, branches=rows,
                deviation=deviation, storage=size), times


def run(out, folder, batch, condition, cue, start):
    stop()
    key = f'b{batch}-{condition}-96'
    saved = json.loads((EPISODES/'results'/key/'train.json').read_bytes())
    assert saved == json.loads((folder/'train.json').read_bytes())
    assert saved['condition'] == condition and saved['seed'] == 278000+1000*batch
    assert saved['sources'] == hashes() and saved['end'] == 96
    p = read_base(folder/'shared.npz')[0]
    for value in p.values():
        value.flags.writeable = False
    shared = fingerprint(p)
    assert shared == saved['finish'][0]
    questions = [[16+i,24+j,cue] for i in range(4) for j in range(4)] + prior.OLD
    samples, times = [], []
    for index in range(start, start+8):
        record, timing = sample(p, questions, index)
        assert fingerprint(p) == shared
        samples.append(record)
        times.extend(timing)
    stop()
    out.mkdir(parents=True, exist_ok=False)
    prior.dump(out/'trace.json.gz', dict(shared=shared, key=key, cue=cue, questions=questions,
                                        start=start, samples=samples))
    prior.dump(out/'time.json', times)
    print(key, cue, start, len(times), flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    cli.add_argument('folder', type=Path)
    cli.add_argument('batch', type=int, choices=(0, 1))
    cli.add_argument('condition', choices=('single', 'multi'))
    cli.add_argument('cue', type=int, choices=(33, 34, 35))
    cli.add_argument('start', type=int, choices=(0, 8))
    run(**vars(cli.parse_args()))
