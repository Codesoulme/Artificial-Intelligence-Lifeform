"""Local counterfactual readout using only observed feedback."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from blindread_1430.reader import reader, prepare


def choose(gain):
    total = gain.sum(axis=-2)
    stable = (gain > 0).sum(axis=-2) >= 2
    choices = {}
    for name, value in [('windows', np.where(stable[0], total[0], 0)),
                        ('pooled', total[0]), ('shifted', np.where(stable[1], total[1], 0))]:
        best = value.max(-1)
        unique = (value == best[..., None]).sum(-1) == 1
        choices[name] = np.where(unique & (best >= 2), value.argmax(-1), -1)
    return choices


def repair(request):
    assert set(request) == {'public', 'state', 'questions', 'obs', 'reply'}
    public, state = request['public'], request['state']
    weights = np.array(public['weights'])
    vocab = {s: i+1 for i, s in enumerate(public['tokens'])}
    base = (np.array(public['bank']) @ state['matrix']).argmax(-1).reshape(16, 4, 8)
    rows = np.array([[reader.indices(state['names'][i], reader.select(q, weights, vocab), False)
                      for i, q in enumerate(line)] for line in request['questions']])
    assert rows.shape == (96, 16, 4) and rows.min() >= 0
    room, lamp, off, on = rows.transpose(2, 0, 1)
    t, i = np.indices(room.shape)
    x = np.asarray(request['obs'])
    y = np.asarray(request['reply'])
    address = base[i, room]
    pan = np.where(x[t, i, 4+address[t, i, 4+lamp]], on, off)
    baseline = x[t, i, address[t, i, pan]]
    gain = np.zeros((2, 16, 4, 8, 3, 4), dtype=int)
    for k in range(4):
        branch = np.where(x[t, i, 4+k], on, off)
        for slot, pred in ((pan, x[:, :, k]), (4+lamp, x[t, i, address[t, i, branch]])):
            for shift in (0, 1):
                feedback = np.roll(y, shift, axis=0)
                delta = (pred == feedback).astype(int) - (baseline == feedback)
                np.add.at(gain[shift], (i, room, slot, t//32, k), delta)
    return dict(gain=gain.tolist(), decisions={k: v.tolist() for k, v in choose(gain).items()})


def evaluate(req, material):
    assert set(req) == {'names', 'addresses'}
    parsed, x, _ = material
    slots = np.array([[reader.indices(req['names'][i], s, False) for i, s in enumerate(line)]
                      for line in parsed])
    assert slots.min() >= 0
    room, lamp, off, on = np.tile(slots, (2, 1, 1)).transpose(2, 0, 1)
    t, i = np.indices(room.shape)
    result = {}
    for name, array in req['addresses'].items():
        row = np.array(array)[i, room]
        branch = np.where(x[t, i, 4+row[t, i, 4+lamp]], on, off)
        result[name] = x[t, i, row[t, i, branch]].tolist()
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    for line in sys.stdin.buffer:
        req = json.loads(line)
        if sys.argv[1] == 'vote':
            result = repair(req)
        elif set(req) == {'public', 'packet'}:
            material = prepare(req['public'], req['packet'])
            result = True
        else:
            result = evaluate(req, material)
        print(json.dumps(result, separators=(',', ':')), flush=True)
