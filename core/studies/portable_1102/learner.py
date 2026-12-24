"""SPORA offline research learner for synthetic scalar control tasks."""
from io import BytesIO
from pkgutil import get_data
import numpy as np
from .experience_bank import initialize, observe, act

__all__ = ['Learner']
_MODELS = ('net0','net1','net2','poly')
_FORMAT = 'spora.control.1102.1'
_ACTIONS = np.linspace(-1., 1., 4)


def _weights(name):
    if name not in _MODELS:
        raise ValueError('Unknown representation')
    if name == 'poly':
        return None
    with np.load(BytesIO(get_data(__package__, name+'.npz')), allow_pickle=False) as f:
        return dict(f)


def _values(values, shape):
    a = np.asarray(values, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError('Invalid shape or non-finite values')
    return a


def _examples(points, outcomes, n):
    x = _values(points, (n, 2))
    y = _values(outcomes, (n,))
    if np.any(np.abs(x[:, 0]) > .75) or np.any(np.abs(x[:, 1]) > 1.):
        raise ValueError('Outside observation range')
    return x[None], y[None]


class Learner:
    """One simulated individual. Each visit returns a new learner."""
    def __init__(self, points, outcomes, *, model):
        x, y = _examples(points, outcomes, 8)
        self._model = model
        self._weights = _weights(model)
        self._state = initialize(self._weights, x, y, 3)
        self._route = np.zeros(1, dtype=np.int64)

    @property
    def model(self):
        return self._model

    @property
    def location(self):
        return int(self._route[0])

    def visit(self, points, outcomes):
        x, y = _examples(points, outcomes, 4)
        state, route = observe(self._weights, self._state, x, y)
        other = type(self).__new__(type(self))
        other._model, other._weights = self._model, self._weights
        other._state, other._route = state, route
        other._validate()
        return other

    def choose(self, readings, goals):
        x = np.asarray(readings, dtype=np.float64)
        if x.ndim != 1 or not len(x) or np.any(np.abs(x) > .75) or not np.isfinite(x).all():
            raise ValueError('Expected finite readings in [-.75, .75]')
        t = _values(goals, x.shape)
        q = np.stack(np.broadcast_arrays(x[:, None], _ACTIONS), -1).reshape(1, -1, 2)
        return act(self._weights, self._state, self._route, q, t[None])[0]

    def _validate(self):
        width = 6 if self.model == 'poly' else 12
        shapes = dict(old=(1,width,1), m=(1,3,width,1), b=(1,3,width,width), used=(1,3))
        s = self._state
        if s.keys() != shapes.keys():
            raise ValueError('Invalid state fields')
        for k, shape in shapes.items():
            if s[k].shape != shape or s[k].dtype != (np.bool_ if k == 'used' else np.float64) or not np.isfinite(s[k]).all():
                raise ValueError('Invalid state array')
        if self._route.shape != (1,) or self._route.dtype != np.int64:
            raise ValueError('Invalid route format')
        if not 0 <= self.location <= 3 or (self.location and not s['used'][0, self.location-1]):
            raise ValueError('Invalid route')
        if np.any(s['used'][:,1:] & ~s['used'][:,:-1]) or not np.array_equal(s['b'], s['b'].swapaxes(-1,-2)):
            raise ValueError('Invalid ordering or covariance')
        if np.any(s['m'][~s['used']] != 0) or np.any(s['b'][~s['used']] != np.eye(width)/.04):
            raise ValueError('Inactive locations must be empty')
        try:
            np.linalg.cholesky(s['b'])
        except np.linalg.LinAlgError as exc:
            raise ValueError('Invalid covariance') from exc

    def snapshot(self):
        self._validate()
        f = BytesIO()
        np.savez(f, version=np.array(_FORMAT), model=np.array(self.model), route=self._route, **self._state)
        return f.getvalue()

    @classmethod
    def restore(cls, blob):
        # Only use snapshots from a trusted local experiment.
        obj = cls.__new__(cls)
        with np.load(BytesIO(blob), allow_pickle=False) as f:
            data = dict(f)
        if data.pop('version').item() != _FORMAT:
            raise ValueError('Incompatible snapshot')
        obj._model = data.pop('model').item()
        obj._weights = _weights(obj.model)
        obj._route = data.pop('route')
        obj._state = data
        obj._validate()
        return obj
