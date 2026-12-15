"""Compare single-history and paired proposals with the same signed feedback and held-out inputs."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from scripts import audit_spora_ui_roles as old
from scripts import capture_spora_ui_case_change as fresh
from scripts import check_spora_ui_choice_bias as bias
from spora import research_ui_paired as paired


def controls(heads, vectors, view):
    head = heads.get(paired.VIEWS[view])
    result = {}
    for q, vector in vectors.items():
        decisions = []
        for p, x in enumerate(vector.reshape(2, 2, -1)):
            sign = head.sign(x[view]) if head else 0
            decisions.append(None if not sign else p if sign > 0 else 1-p)
        result[q] = tuple(decisions)
    return result


def score(rows, predictions, name):
    outcomes = []
    with closing(sqlite3.connect(':memory:')) as db:
        for row in rows:
            choice = predictions[row['question']][row['previous']]
            if choice is None:
                correct = False
            elif name == 'letters':
                query = ('SELECT UPPER(?)', 'SELECT LOWER(?)')[choice]
                actual = db.execute(query, ('AbC',)).fetchone()[0]
                correct = actual == ('ABC', 'abc')[row['expected']]
            elif name == 'unseen':
                correct = old.execute(choice) == old.EXPECTED[row['expected']]
            else:
                correct = old.single.execute(choice, [8, -10, 22, 0]) == (-10, 22)[row['expected']]
            outcomes.append(dict(choice=choice, correct=correct))
    counts = bias.profile(rows, outcomes)
    counts['blocks'] = [sum(r['correct'] for r in outcomes[i:i+4]) for i in range(0, len(rows), 4)]
    counts['rows'] = outcomes
    return counts


def proposals(model, vectors, hybrid):
    normal = model.predict(vectors, hybrid=hybrid)
    reversed_inputs = {q: x.reshape(2, -1).flip(0).flatten() for q, x in vectors.items()}
    swapped = model.predict(reversed_inputs, hybrid=hybrid)
    for q, pair in normal.items():
        if tuple(None if x is None else 1-x for x in reversed(pair)) != swapped[q]:
            raise ValueError('Choice depended on catalog order')
    return normal


def run(source, folder, verify):
    old.run(source, verify=True)
    original = json.loads((source / 'audit.json').read_bytes())
    records = source / 'feedback'
    manifest = json.loads((records / 'sources.json').read_bytes())
    keys = [old.demo.Ed25519PublicKey.from_public_bytes(bytes.fromhex(k)) for k in manifest['public']]
    groups = old.capture.groups()
    examples = groups.pop('practice')
    groups['letters'] = fresh.cases()
    features = old.capture.features(source)
    training = {r['question']: features[r['question']] for r in examples}
    inputs = {q: x for q, x in features.items() if q not in training}
    inputs.update(fresh.features(folder))
    stages = {}
    for stage in old.collector.STAGES:
        store = old.demo.open_state(records / (stage + '.json'), old.single.VERSION)
        learner = old.single.learner(*keys)
        reference = old.roles.fit(learner, store, training)
        model = paired.PairedActions(learner, store, training)
        if (model.head != manifest['stages'][stage] or bool(model.readouts) != bool(reference)
                or len(model.pairs) * 2 != sum(map(len, learner.examples.values()))):
            raise ValueError('Incorrect pair evidence')
        choices = {name: controls(reference, inputs, i) for i, name in enumerate(paired.VIEWS)}
        choices.update(paired=proposals(model, inputs, False), hybrid=proposals(model, inputs, True))
        stages[stage] = {}
        for method, predictions in choices.items():
            scores = {k: score(rows, predictions, k) for k, rows in groups.items()}
            if method in paired.VIEWS:
                for key, batch in scores.items():
                    if key != 'letters' and batch['rows'] != original['stages'][stage][method][key]['rows']:
                        raise ValueError('Original control drift')
            stages[stage][method] = scores
            if stage in ('simple', 'full'):
                print(stage, method, {k: (r['exact'], r['both']) for k, r in scores.items()},
                      scores['letters']['blocks'], flush=True)
    if (stages['simple'] != stages['reverted'] or any(
            r['choice'] is not None for scores in stages['empty'].values()
            for split in scores.values() for r in split['rows'])):
        raise ValueError('Paired withdrawal mismatch')
    files = [Path(f) for f in (__file__, fresh.__file__, paired.__file__, bias.__file__)]
    files.extend([Path(paired.__file__).with_name('research_ui_scope.py'),
                  Path(paired.__file__).with_name('research_ui_pointers.py'),
                  folder / 'case.pt', source / 'audit.json'])
    report = dict(format='spora-ui-paired-v1', synthetic=True, cases=groups, stages=stages,
                  sources={p.name: old.digest(p) for p in files})
    path = folder / 'paired.json'
    if verify:
        if report != json.loads(path.read_bytes()):
            raise ValueError('Paired replay mismatch')
    else:
        with path.open('xb') as stream:
            stream.write(old.single.feedback.canonical_payload(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.source, args.folder, args.verify)
