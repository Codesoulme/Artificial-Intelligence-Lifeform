"""One persistent individual. The environment and scoring key live outside this module."""
import hashlib
import json
import numpy as np
import fast190
import spora189 as core
import slow197 as slow
from kernels import basis, net, project, route, unit, vocabulary, write_rows

fast190.enable()
ARMS = ('core', 'table', 'frozen', 'online', 'gate_table')


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def public_seed(seed):
    p = core.init(seed)
    # Fixed scaling of public expert features, before any contact with the world.
    for j in (0, 1):
        p[f'm4.P{j}a'] *= 16
        p[f'm4.P{j}b'] /= 16
    return p


class Backbone:
    def __init__(self, p):
        self.p = p
        self.signature = digest({k: [v.shape, v.dtype.str, hashlib.sha256(v.tobytes()).hexdigest()]
                                 for k, v in p.items()})
        self.q = vocabulary().reshape(96, 10)
        x, b, f, _ = project(p, self.q.reshape(8, 12, 10), core)
        self.x = (x*f).reshape(96, 96)[:, 64:]
        self.b = b.reshape(96, 4)
        r = p['m4.out'] @ (p['final'].astype(float)[:, None]*p['tokens'][1:5].T)
        self.axes = basis(r).T
        self.readout = self.axes @ r
        self.size = sum(v.nbytes for v in p.values())
        self.index_size = sum(v.nbytes for v in (self.q, self.x, self.b, self.axes, self.readout))

    def read(self, rows, keys):
        q = self.q[keys]
        n = len(keys)
        raw, _, scale, _ = project(self.p, q[None], core)
        x = (raw*scale)[0, :, 64:]
        chosen = route({'x': self.x}, x)
        np.testing.assert_array_equal(chosen, keys)
        delta = (unit(x)[:, :, None]*(rows[chosen] @ self.axes)[:, None, :]).astype('f')
        local = slow.initial(self.p, n)
        for j in (0, 1):
            local[f'm4.P{j}b'] += delta[:, j*16:(j+1)*16]
        scores = slow.forward(self.p, local, core.start(self.p, n), q[:, None])
        return scores.reshape(n, 4).argmax(1)


def features(items):
    a, b, s = np.asarray(items).T
    return np.column_stack((np.eye(8)[a], np.eye(8)[b], s, np.ones(len(s))))


class Person:
    def __init__(self, arm, seed, backbone=None):
        if arm not in ARMS:
            raise ValueError('unknown arm')
        self.arm, self.seed, self.backbone = arm, seed, backbone
        self.events = []
        rng = np.random.default_rng(seed)
        self.gate = (np.full(128, -1, 'i1') if arm == 'table' else
                     rng.normal(0, .08, 229 if arm == 'online' else 18))
        if arm in ('core', 'frozen'):
            self.places = np.zeros((96, 3), 'f')
        elif arm == 'online':
            self.places = np.zeros((97, 4), 'f')
        else:
            self.places = np.full(96, -1, 'i1')

    def state(self):
        return dict(version=1, arm=self.arm, seed=self.seed,
                    backbone=self.backbone.signature if self.backbone else None,
                    events=self.events.copy(), gate=self.gate.tolist(), places=self.places.tolist())

    @classmethod
    def restore(cls, record, signature, arm, seed, backbone):
        if digest(record) != signature:
            raise ValueError('inconsistent snapshot')
        self = cls(arm, seed, backbone)
        for name in ('places', 'gate'):
            template = getattr(self, name)
            v = np.asarray(record[name], dtype=template.dtype)
            if v.shape != template.shape or not np.isfinite(v).all():
                raise ValueError('invalid parameters')
            setattr(self, name, v)
        self.events = list(record['events'])
        if digest(self.state()) != signature:
            raise ValueError('wrong identity, version, model or precision')
        return self

    def transitions(self, items):
        if self.arm == 'table':
            return self.gate[np.asarray(items) @ [16, 2, 1]]
        return (net(features(items), self.gate, self.arm == 'online') > .5).astype(int)

    def teach_rules(self, items, labels):
        if self.arm == 'table':
            self.gate[np.asarray(items) @ [16, 2, 1]] = labels
        elif self.arm != 'frozen':
            x, y = features(items), np.asarray(labels)
            m, v = np.zeros_like(self.gate), np.zeros_like(self.gate)
            for t in range(1, 321):
                _, g = net(x, self.gate, self.arm == 'online', y)
                m = .9*m + .1*g
                v = .999*v + .001*g*g
                self.gate -= .03*m/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1.e-8)
        self.events.append(dict(action='learn_rules', examples=len(items)))

    def directions(self, keys):
        if self.backbone:
            return self.backbone.read(self.places, keys)
        if self.arm == 'online':
            return (self.places[keys]+self.places[-1]).argmax(1)
        return self.places[keys]

    def teach_places(self, keys, values):
        if self.arm == 'frozen':
            return False
        if self.arm == 'core':
            b = self.backbone
            update = write_rows(b.x[keys], b.b[keys], b.readout, np.asarray(values))
            candidate = self.places.copy()
            candidate[keys] = update
            if np.linalg.norm(candidate.astype(float)) > 3.6:
                return False
            self.places = candidate
        elif self.arm == 'online':
            for _ in range(32):
                scores = self.places[keys] + self.places[-1]
                prob = slow.probabilities(scores)
                step = .3*(np.eye(4)[values]-prob)
                self.places[keys] += step
                self.places[-1] += step.mean(0)
        else:
            self.places[keys] = values
        return True

    def lesson(self, keys, values):
        written = self.teach_places(keys, values)
        self.events.append(dict(action='learn_places', keys=keys, written=written))

    def notice(self, key, claim, ask):
        prior = int(self.directions([key])[0])
        event = dict(action='notice', key=key, prior=prior, claim=claim,
                     conflict=prior != claim, replies=[], written=False)
        if prior != claim:
            for source in range(3):
                answer = ask(key, source)
                event['replies'].append(answer)
                if event['replies'].count(answer) == 2:
                    if answer == claim:
                        event['written'] = self.teach_places([key], [claim])
                    break
        self.events.append(event)
