"""Check signed prefix replay against independently specified transitions and dense ridge solves."""

import argparse
import json
from pathlib import Path

import torch

from scripts import audit_spora_ui_single_feedback as experiment


audit = experiment.study.audit
demo = experiment.demo
EXPECTED = {
    'empty': (8, ()), 'first': (17, (0,)), 'uneven': (44, (0, 3, 4, 7)),
    'full': (80, (0, 3, 4, 7, 1, 2, 5, 6)), 'conflict': (89, (3, 4, 7, 1, 2, 5, 6)),
    'resolved': (90, (0, 3, 4, 7, 1, 2, 5, 6)), 'withdrawn': (98, ()),
}


def independent(states, ids, vectors):
    expected = {}
    for p, previous in enumerate(experiment.EFFECTS):
        records = [experiment.TRAIN[i] for i in ids if experiment.TRAIN[i][0] == p]
        if not records:
            continue
        keys = torch.stack([vectors[q] for _, q, _ in records]).double()
        keys = torch.nn.functional.normalize(keys, dim=1)
        targets = torch.tensor([[1., -1.] if j == 0 else [-1., 1.] for _, _, j in records],
                               dtype=torch.double)
        gram = keys @ keys.T + 1e-4 * torch.eye(len(keys), dtype=torch.double)
        weights = torch.linalg.solve(gram, targets)
        expected[previous] = keys, weights
        if previous not in states:
            raise ValueError('Missing history shard')
        saved = states[previous]
        if (not torch.equal(saved['keys'], keys) or not torch.equal(saved['targets'], targets)
                or not torch.allclose(saved['coefficients'], weights, atol=1e-9, rtol=1e-9)
                or not torch.allclose(saved['factor'] @ saved['factor'].T, gram, atol=1e-10, rtol=1e-10)):
            raise ValueError('Independent transition mismatch')
    if expected.keys() != states.keys():
        raise ValueError('Unexpected learned history')
    return expected


def verify(folder):
    torch.set_num_threads(1)
    vectors = experiment.features(folder, False)
    out = folder / 'snapshots'
    report = json.loads((out / 'report.json').read_bytes())
    files = experiment.SOURCES
    if (report['format'] != 'spora-ui-single-feedback-v1' or report['synthetic'] is not True
            or report['capture'] != experiment.study.digest(folder / 'vectors.pt')
            or report['cases'] != experiment.feedback.fingerprint([experiment.TRAIN, experiment.TEST])
            or report['scripts'] != {Path(p).name: experiment.study.digest(Path(p)) for p in files}
            or report['states'].keys() != EXPECTED.keys()):
        raise ValueError('Mismatched experiment')
    keys = [demo.Ed25519PublicKey.from_public_bytes(bytes.fromhex(v)) for v in report['public']]
    prior = []
    for stage, (size, ids) in EXPECTED.items():
        store = demo.open_state(out / (stage + '.json'), experiment.VERSION)
        store.state.verify_event_ledger()
        events = store.state.all_ledger_events()
        if len(events) != size or events[:len(prior)] != prior:
            raise ValueError('Missing or forked history')
        prior = events
        model = experiment.learner(*keys)
        model.refresh(store, vectors)
        actual = experiment.evaluate(model, vectors)
        actual['unrestricted'] = experiment.evaluate(model, vectors, extrapolate_one_class=True)['summary']
        if actual != report['states'][stage]:
            raise ValueError('Different replay choices')
        states = torch.load(out / (stage + '.pt'), weights_only=True, map_location='cpu')
        if states.keys() != model.banks.keys():
            raise ValueError('Different parameter scopes')
        for k, saved in states.items():
            rebuilt = vars(model.banks[k])
            if saved.keys() != rebuilt.keys():
                raise ValueError('Missing checkpoint fields')
            for name, value in rebuilt.items():
                other = saved[name]
                if isinstance(value, torch.Tensor):
                    if other.dtype != value.dtype or not torch.equal(value, other):
                        raise ValueError('Different incremental weights')
                elif value != other:
                    raise ValueError('Different model metadata')
        dense = independent(states, ids, vectors)
        for row in actual['rows']:
            previous = experiment.EFFECTS[row['previous']]
            prediction = None
            if previous in dense and len({experiment.TRAIN[i][2] for i in ids
                                           if experiment.TRAIN[i][0] == row['previous']}) == 2:
                keys_x, weights = dense[previous]
                query = torch.nn.functional.normalize(vectors[row['question']].double(), dim=0)
                scores = (query @ keys_x.T) @ weights
                if scores[0] != scores[1]:
                    prediction = experiment.EFFECTS[int(scores.argmax())]
            if row['choice'] != prediction:
                raise ValueError('Unexpected held prediction')
        print(stage, size, len(ids), sum(r['correct'] for r in actual['rows']))
    states = report['states']
    if (states['first']['practice'] != ['minimum'] + [None] * 7
            or any(r['choice'] is not None for r in states['first']['rows'])):
        raise ValueError('One-class extrapolation')
    for before, after in [('empty', 'withdrawn'), ('full', 'resolved')]:
        if any(states[before][k] != states[after][k] for k in ('practice', 'rows', 'sources', 'blocked')):
            raise ValueError('Rollback mismatch')
    if (states['conflict']['practice'][0] is not None or states['conflict']['practice'][1] != 'maximum'
            or states['conflict']['blocked'] != [['minimum', experiment.TRAIN[0][1]]]):
        raise ValueError('Conflict crossed history boundary')
    if demo.open_state(out / 'current.json', experiment.VERSION).state.all_ledger_events() != prior:
        raise ValueError('Unexpected live ledger')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    verify(parser.parse_args().folder)
