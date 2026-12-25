"""Verify the causal, differentiable path and exact reset, without exporting weights."""
import json
import sys
import hashlib
from pathlib import Path
import numpy as np
from temporary import Temporary, native, ce, fingerprint, net, HERE, CORE, SITE


def reject(fn):
    try:
        fn()
    except RuntimeError:
        return
    raise AssertionError('invalid order accepted')


def differences(p, question, target, grad, rng):
    unit = grad / np.linalg.norm(grad)
    other = rng.normal(size=grad.shape)
    errors = []
    for v in (unit, unit + other/np.linalg.norm(other)):
        v = v/np.linalg.norm(v)
        def loss(h):
            return ce(native({**p, SITE:p[SITE]+v*h}, question), target)
        measured = (loss(1e-5)-loss(-1e-5))/2e-5
        exact = float(np.vdot(v, grad))
        error = abs(measured-exact)/max(1e-8, abs(measured), abs(exact))
        assert error < 1e-5, (exact, measured)
        errors.append([exact, measured, error])
    return errors


def run(seed):
    base = net.init(seed, np.float64)
    for a in base.values():
        a.flags.writeable = False
    initial = fingerprint(base)
    permutation = np.random.default_rng(seed+500).permutation(4)
    rng = np.random.default_rng(seed+1000)
    question0 = [32, 16, 24]
    original = native(base, question0).tobytes()
    records = []
    with Temporary(base) as task:
        reject(lambda: task.receive(0))
        for i in range(4):
            assert not (HERE/'STOP').exists()
            question = [32, 16+i, 24+i]
            probe = [32, 16+i, 24+(i+1)%4]
            p = task.weights()
            frozen = native(base, question)
            before = native(p, probe)
            with Temporary(base) as alternative:
                alternative.delta[:] = task.delta
                score = task.predict(question)
                other = alternative.predict(question)
                reject(lambda: task.predict(probe))
                assert score.tobytes() == other.tobytes() == native(p, question).tobytes()
                assert score.tobytes() == native(p, question, dummy=4).tobytes()
                # The receipt is revealed only once both predictions are closed to edits.
                target = int(permutation[i])
                grad = task.receive(target)
                alternative.receive((target+1)%4)
                counter = native(alternative.weights(), probe)
            reject(lambda: task.receive(target))
            assert not alternative.delta.any() and alternative.pending is None
            diff = differences(p, question, target, grad, rng)
            after = task.weights()
            assert {k for k in p if not np.array_equal(p[k], after[k])} == {SITE}
            post = native(after, question)
            assert ce(post, target) < ce(score, target)
            later = native(after, probe)
            effect = float(np.max(abs(later-before)))
            fork = float(np.max(abs(later-counter)))
            assert min(effect, fork) > 1e-9
            assert native(base, question).tobytes() == frozen.tobytes() and fingerprint(base) == initial
            records.append(dict(step=i+1, question=question, frozen=frozen.tolist(), prediction=score.tolist(),
                                receipt=target, gradient=float(np.linalg.norm(grad)), differences=diff,
                                loss=[ce(score,target), ce(post,target)], probe=probe, probeBefore=before.tolist(),
                                probeAfter=later.tolist(), counterfactual=counter.tolist(), effect=effect, fork=fork,
                                deltaNorm=float(np.linalg.norm(task.delta)), weight=fingerprint({SITE:after[SITE]})))
    class Interrupted(Exception):
        pass
    try:
        with Temporary(base) as interrupted:
            interrupted.predict(question0)
            interrupted.receive(2)
            assert interrupted.delta.any()
            interrupted.predict(question0)
            raise Interrupted()
    except Interrupted:
        pass
    for item in (interrupted, task):
        reject(lambda: item.predict(question0))
        assert item.pending is None and not item.delta.any() and fingerprint(item.weights()) == initial
        assert native(item.weights(), question0).tobytes() == original
    assert fingerprint(base) == initial
    return dict(seed=seed, base=initial, parameters=net.count(base), bytes=task.delta.nbytes,
                records=records, normalReset=True, exceptionReset=True, isolated=True)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    out = Path(sys.argv[1])
    paths = [HERE/'PLAN.md', HERE/'check.py', HERE/'temporary.py', CORE/'spora189.py', CORE/'tape189.py']
    sources = {p.name:hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in paths}
    data = dict(python=sys.version.split()[0], numpy=np.__version__, sources=sources,
                people=[run(seed) for seed in range(275000, 275004)])
    with out.open('x', encoding='utf8') as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, indent=2)
        f.write('\n')
    print('passed', len(data['people']), 'x 4')
