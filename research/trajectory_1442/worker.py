"""Online updates with a separate, read-only-at-the-end running sum."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'extend288_1429'))
from learner import public, select, indices, update


def resume(request):
    assert set(request) == {'public', 'state', 'questions', 'x', 'y'}
    weights, vocab, bank = public(request['public'])
    names = request['state']['names']
    memory = np.array(request['state']['matrix'])
    total = np.zeros_like(memory)
    assert len(request['questions']) == 96
    for line, x, y in zip(request['questions'], request['x'], request['y'], strict=True):
        take = np.array([indices(names[i], select(q, weights, vocab), False)
                         for i, q in enumerate(line)])
        assert take.shape == (16, 4) and take.min() >= 0
        update(memory, bank, take, np.array(x), np.array(y))
        total += memory
    return dict(names=names, matrix=memory.tolist(), average=(total / 96).tolist())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    for line in sys.stdin.buffer:
        print(json.dumps(resume(json.loads(line)), allow_nan=False), flush=True)
