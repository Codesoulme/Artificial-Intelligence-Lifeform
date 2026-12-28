"""Encode verified values and induced binary roles together in a four-layer copy."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from twinrole_1378.train import read, save, infer, answer
from livewrite_1285.probe import inspect, write, ARMS
from response_1267.probe import Reader, check, net, stamp, reset, np, fingerprint
from cycle_1268.stream import layout


def retrieve(step):
    return [np.array(r['score'])[:6].sum(1).argmax(1).tolist() for r in step['reads']]


def respond(memory, questions):
    return {family: [answer(memory, q) for q in queries] for family, queries in questions.items()}


def run(dest, base, gate, seed, trained, fit):
    check()
    model = Reader(base, gate, seed, 'cue', trained)
    start = fingerprint(model.p)
    turn = int(seed == 283000)
    items = layout(turn)[::1-2*turn]
    histories = fit['histories']
    assert len(histories) == len(ARMS) == len(set(map(tuple, items))) == 8
    state = net.start(model.p, len(histories))
    size = sum(array.nbytes for array in state.values()) // len(histories)
    steps = []

    def teach(batch, slot, values, count, init):
        check()
        before = [stamp(batch, i) for i in range(8)]
        stats = [None] * 8
        for value in sorted(set(values)):
            destinations = [slot if x == value else None for x in values]
            evidence = write(model, batch, items, destinations, value, count, init)
            for j, address in enumerate(destinations):
                if address is not None:
                    stats[j] = evidence[j]
        return dict(slot=slot, values=values, before=before, stats=stats,
                    after=[stamp(batch, i) for i in range(8)], reads=inspect(model, batch, items))

    try:
        for slot in range(3):
            values = [h['checked'][slot] for h in histories]
            steps.append(teach(state, slot, values, slot+1, True))
        induced = [infer(values[:3], h['reports']) for values, h in zip(retrieve(steps[-1]), histories)]
        for slot in range(3):
            steps.append(teach(state, slot+3, [v[slot] for v in induced], slot+4, True))
        del induced
        for slot in range(3):
            steps.append(teach(state, slot, [h['later'][slot] for h in histories], 6, False))
        final = retrieve(steps[-1])
        responses = [respond(row, fit['questions']) for row in final]
        marks = [stamp(state, i) for i in range(8)]
        branches = []
        for slot in range(3, 6):
            branch = {k: v.copy() for k, v in state.items()}
            try:
                values = [int(row[slot] == 0) for row in final]
                intervention = teach(branch, slot, values, 6, False)
                intervention['answers'] = [respond(row, fit['questions']) for row in retrieve(intervention)]
                branches.append(intervention)
            finally:
                reset(branch)
            assert all(not v.any() for v in branch.values())
            assert marks == [stamp(state, i) for i in range(8)]
        model.check()
        assert fingerprint(model.p) == start
    finally:
        reset(state)
    assert all(not v.any() for v in state.values())
    save(dest, str(seed)+'.json.gz', dict(seed=seed, items=items, steps=steps, branches=branches,
         answers=responses, bytes=size, weights=start, projection=model.projection, extra=model.extra))
    print('Checked twin role reads and single-slot interventions', seed)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    dest, base, gate, seed, trained, fit = sys.argv[1:]
    run(Path(dest), Path(base), Path(gate), int(seed), Path(trained), read(Path(fit)))
