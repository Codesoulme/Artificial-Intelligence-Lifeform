"""Run the locked study in smaller jobs without changing the score or the candidate stream."""
import sys
from pathlib import Path

import numpy as np

import study as experiment
from stateonly_1420.train import labels


def prepare_text(seed, dest):
    roles, _ = experiment.candidates(seed)
    code = labels(seed+500000)
    raw = experiment.questions96(seed+14460000, roles.reshape(-1,16,4), code, 'extra')
    assert len(raw) == 288*8*16
    experiment.save(dest, f'text-{seed}.json.gz', raw)


def group(seed, dest, index):
    original = experiment.questions96
    def cached_questions(value, roles, code, condition):
        if value != seed+14460000:
            return original(value, roles, code, condition)
        assert condition == 'extra' and code == labels(seed+500000)
        assert np.array_equal(roles, experiment.candidates(seed)[0].reshape(-1,16,4))
        return experiment.read(dest/f'text-{seed}.json.gz')
    experiment.questions96 = cached_questions
    arms = experiment.ARMS
    # Preserve the original index, including alternating clean and block feedback.
    experiment.ARMS = arms[2*index:2*index+2]
    original_read = experiment.read
    def paired_read(path):
        value = original_read(path)
        if path.name == f'{seed}.json.gz' and path.parent.parent.name == 'trajectory_1442':
            rec = value['record']
            for name in ('states','picks'):
                rec[name] = [row[2*index:2*index+2] for row in rec[name]]
        return value
    experiment.read = paired_read
    with experiment.worker('vote') as vote, experiment.worker('read') as reader:
        doc = experiment.run(seed, experiment.ROOT/'trajectory_1442/results', vote, reader)
        for child in (vote,reader):
            child.stdin.close()
            assert child.wait(timeout=10) == 0
    assert set(doc['results']) == set(experiment.ARMS)
    experiment.save(dest, f'group{index}-{seed}.json.gz', doc)


def assemble(seed, dest):
    result = {}
    for index in range(3):
        doc = experiment.read(dest/f'group{index}-{seed}.json.gz')
        assert doc['seed'] == seed and set(doc['results']) == set(experiment.ARMS[2*index:2*index+2])
        result.update(doc['results'])
    assert set(result) == set(experiment.ARMS)
    experiment.save(dest, f'{seed}.json.gz', dict(seed=seed, results=result))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    seed, dest, phase = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    assert seed in experiment.SEEDS
    if phase == 'text':
        prepare_text(seed, dest)
    elif phase == 'assemble':
        assemble(seed, dest)
    else:
        group(seed, dest, int(phase))
