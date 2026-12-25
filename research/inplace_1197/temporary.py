"""SPORA T with a temporary third-block update. Feedback is absent from predict()."""
import hashlib
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / 'core/journey'
if not CORE.is_dir():
    CORE = HERE.parents[1] / 'github_core/core/journey'
sys.path.insert(0, str(CORE))
import spora189 as net
from tape189 import Tensor, cross

SITE = 'b3.down'
OPTIONS = np.arange(1, 5)


def fingerprint(arrays):
    h = hashlib.sha256()
    for k, v in sorted(arrays.items()):
        h.update(k.encode())
        h.update(v.tobytes())
    return h.hexdigest()


def graph(params, questions, state=None, track=()):
    """One independent event per row. No answers or write flags from outside."""
    tokens = np.asarray(questions, dtype=int)
    assert tokens.ndim == 2 and tokens.min() > 0 and tokens.max() < net.V
    n, t = tokens.shape
    p = {k: Tensor(v, track=k in track) for k, v in params.items()}
    x = p['tokens'][tokens] + p['position'][:t]
    ends = np.full(n, t-1, int)
    zeros = np.zeros((n, 1), dtype=params['tokens'].dtype)
    dummy = np.ones((n, 1), int)
    assert net.L == 4 and net.SITES == (2, 4)
    for i in range(1, 5):
        x = net.block(x, p, i)
        if i in net.SITES:
            x = net.memory(x, p, i, n, 1, ends, zeros, dummy, zeros, state,
                           'off', None, lambda: None)[0]
    last = net.final_positions(net.norm(x)*p['final'], ends)
    return last @ p['tokens'][OPTIONS].swap(), p


def native(params, question, state=None, dummy=1):
    z = np.zeros((1, 1), int)
    batch = np.array([[question]]), z, z+dummy, z, 0, OPTIONS
    return net.forward(params, batch, state=state, mode='off')['scores'][0, 0]


def ce(scores, target):
    shifted = scores - np.max(scores)
    return float(np.log(np.exp(shifted).sum()) - shifted[target])


class Temporary:
    def __init__(self, base, rate=.002):
        self.base = base
        self.rate = rate
        self.delta = np.zeros_like(base[SITE])
        self.pending = None
        self.closed = False

    def __enter__(self):
        assert not self.closed
        return self

    def __exit__(self, *exc):
        self.delta.fill(0)
        self.pending = None
        self.closed = True

    def weights(self):
        return {**self.base, SITE: self.base[SITE]+self.delta}

    def predict(self, question, state=None):
        if self.pending is not None or self.closed:
            raise RuntimeError('not ready to predict')
        scores, p = graph(self.weights(), [question], state, (SITE,))
        self.pending = scores, p[SITE]
        return scores.v[0].copy()

    def receive(self, target):
        if self.pending is None or self.closed:
            raise RuntimeError('no open prediction')
        if target not in range(4):
            raise ValueError(target)
        scores, down = self.pending
        loss = cross(scores, np.array([target]))
        loss.backward()
        self.pending = None
        grad = down.g
        length = np.linalg.norm(grad)
        assert np.isfinite(length) and length > 0
        self.delta -= self.rate * grad / length
        return grad
