"""A batch of independent learners. No access to task labels or prior examples."""
import numpy as np


def transpose(x):
    return x.swapaxes(-1, -2)


def encode(weights, observations):
    x = np.asarray(observations, dtype=np.float64)
    if x.ndim != 3 or x.shape[-1] != 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite [person, point, 2] observations')
    if weights is None:
        a, u = x[..., 0], x[..., 1]
        return np.stack((np.ones_like(a), a, u, a*u, a*a, u*u), -1)
    a, b, c, d = [weights['learned'+str(i)] for i in range(4)]
    return np.concatenate([np.tanh(np.tanh(v@a+b)@c+d) for v in np.array_split(x, min(16, len(x)))])


def initialize(weights, examples, values, slots):
    x = encode(weights, examples)
    n, t, d = x.shape
    if t != 8 or values.shape != (n, t) or not np.isfinite(values).all() or slots < 1:
        raise ValueError('Need eight measured examples per person and positive capacity')
    old = transpose(x) @ np.linalg.solve(x@transpose(x)+.001*np.eye(t), values[..., None])
    return dict(old=old, m=np.zeros((n, slots, d, 1)),
                b=np.broadcast_to(np.eye(d)/.04, (n, slots, d, d)).copy(),
                used=np.zeros((n, slots), dtype=bool))


def observation_cost(covariance, residual):
    sign, logdet = np.linalg.slogdet(covariance)
    if (sign <= 0).any():
        raise ValueError('Invalid predictive covariance')
    return logdet+(transpose(residual)@np.linalg.solve(covariance, residual))[..., 0, 0]


def observe(weights, state, examples, feedback):
    x = encode(weights, examples)
    n, t, d = x.shape
    if t != 4 or feedback.shape != (n, t) or not np.isfinite(feedback).all():
        raise ValueError('Need four finite values per visit')
    y = feedback[..., None]
    old, m, b, used = (state[k] for k in ('old', 'm', 'b', 'used'))
    if old.shape != (n, d, 1) or m.shape != (*used.shape, d, 1) or b.shape != (*used.shape, d, d) or used.shape[0] != n:
        raise ValueError('Incompatible memory dimensions')
    base_cost = observation_cost((.12**2+.05**2)*np.eye(t), y-x@old)
    z = x[:, None]
    s = np.eye(t)+z@b@transpose(z)
    err = y[:, None]-z@m
    costs = observation_cost(.12**2*s, err)
    costs[:, 1:] = np.where(used[:, :-1], costs[:, 1:], np.inf)
    route = np.concatenate((base_cost[:, None], costs), 1).argmin(1)
    # Build a replacement state, leaving the caller's checkpoint intact.
    result = {k: v.copy() for k, v in state.items()}
    rows = np.flatnonzero(route)
    if len(rows):
        dest = route[rows]-1
        cov = b[rows, dest]
        gain = transpose(np.linalg.solve(s[rows, dest], x[rows]@cov))
        result['m'][rows, dest] += gain@err[rows, dest]
        updated = cov-gain@x[rows]@cov
        result['b'][rows, dest] = (updated+transpose(updated))*.5
        result['used'][rows, dest] = True
    return result, route


def act(weights, state, route, questions, target):
    n = len(state['old'])
    if target.ndim != 2 or target.shape[0] != n or not np.isfinite(target).all() or questions.shape != (n, target.shape[1]*4, 2):
        raise ValueError('Expected four candidates per target')
    if route.shape != (n,) or route.dtype.kind not in 'iu' or (route < 0).any() or (route > state['used'].shape[1]).any():
        raise ValueError('Invalid route')
    rows = np.flatnonzero(route)
    chosen = state['old'].copy()
    if len(rows):
        dest = route[rows]-1
        if not state['used'][rows, dest].all():
            raise ValueError('Uninitialized route')
        chosen[rows] = state['m'][rows, dest]
    values = (encode(weights, questions)@chosen).reshape(*target.shape, 4)
    return np.abs(values-target[..., None]).argmin(2).astype(np.int8)
