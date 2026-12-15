"""Replay offline role transfer, checking predicted buttons against real SQL effects."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import torch

from scripts import collect_spora_ui_roles as collector


capture = collector.capture
roles = capture.roles
single = capture.single
demo = single.demo
digest = single.study.digest
CODES = ('sum', 'mean')
EXPECTED = (20, 5)
VERSION = single.feedback.fingerprint([CODES, capture.NEW])


def button(index):
    name = capture.NEW[index]
    action = dict(id='run', label=name, kind='submit', payload=dict(intent=CODES[index]))
    return single.host.parse_generative_ui(dict(format=single.host.FORMAT, root=dict(
        id='stat', type='button', props=dict(label=name), actions=[action])))


def apply(session):
    session.render('terminal-markdown-v1')
    event = session.apply_action('stat', 'run', ui_instance_id=session.current.ui_instance_id,
                                 requires_outcome=True)
    code = event['payload']['declared_payload']['intent']
    index = CODES.index(code)
    if session.current.spec.as_dict()['root']['props']['label'] != capture.NEW[index]:
        raise ValueError('Displayed operation disagrees with action')
    result = execute(index)
    session.record_outcome(event['event_id'], applied=True, state_code=code)
    return result


def execute(index):
    if type(index) is not int or index not in (0, 1):
        raise ValueError('Invalid statistical operation')
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute('CREATE TABLE series(x INTEGER)')
        db.executemany('INSERT INTO series VALUES (?)', [(8,), (-10,), (22,), (0,)])
        result = db.execute(('SELECT SUM(x) FROM series', 'SELECT AVG(x) FROM series')[index]).fetchone()[0]
    if result != EXPECTED[index]:
        raise ValueError('Unexpected SQL effect')
    return result


def revision(previous, question, predict):
    with TemporaryDirectory() as folder:
        path = Path(folder) / 'example.json'
        session = single.host.GenerativeUISession(demo.open_state(path, VERSION))
        session.begin('计算统计量。', button(previous), ui_instance_id='initial')
        apply(session)
        session = single.host.GenerativeUISession.restore(demo.open_state(path, VERSION), 'initial')
        observed = CODES.index(session.current.outcome['state_code'])
        if observed != previous:
            raise ValueError('Wrong restored operation')
        choice = predict(observed)
        if choice is None:
            return None
        session.revise(question, button(choice), ui_instance_id='next')
        result = apply(session)
        restored = single.host.GenerativeUISession.restore(demo.open_state(path, VERSION), 'initial')
        if restored.current.outcome['state_code'] != CODES[choice] or restored.current.state_version != 1:
            raise ValueError('Lost follow-up effect')
        return result


def evaluate(head, view, rows, vectors, *, unseen, interactive):
    results = []
    for row in rows:
        q, previous = row['question'], row['previous']
        x = vectors[q].reshape(2, len(roles.VIEWS), -1)

        def predict(p):
            score = head.sign(x[p, view]) if head is not None else 0
            return None if not score else p if score > 0 else 1 - p

        choice = predict(previous)
        if unseen:
            result = None if choice is None else execute(choice)
            if interactive and revision(previous, q, predict) != result:
                raise ValueError('Choice changed during replay')
            expected = EXPECTED[row['expected']]
        else:
            result = None if choice is None else single.execute(choice, [8, -10, 22, 0])
            expected = (-10, 22)[row['expected']]
        results.append(dict(choice=choice, correct=result == expected))
    exact = [r['correct'] for r in results]
    blocks = [sum(exact[i:i+4]) for i in range(0, len(rows), 4)]
    return dict(exact=sum(exact), complete=blocks.count(4), blocks=blocks, rows=results)


def run(folder, verify):
    torch.set_num_threads(1)
    source = folder / 'feedback'
    manifest = json.loads((source / 'sources.json').read_bytes())
    if manifest['capture'] != digest(folder / 'roles.pt'):
        raise ValueError('Changed role features')
    keys = [demo.Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)) for key in manifest['public']]
    vectors = capture.features(folder)
    sets = capture.groups()
    train = {r['question']: vectors[r['question']] for r in sets['practice']}
    stages = {}
    for stage, count in zip(collector.STAGES, (8, 32, 8, 0), strict=True):
        learner = single.learner(*keys)
        store = demo.open_state(source / (stage + '.json'), single.VERSION)
        heads = roles.fit(learner, store, train)
        if (learner.head != manifest['stages'][stage] or learner.blocked
                or sum(map(len, learner.examples.values())) != count
                or bool(heads) != bool(count)):
            raise ValueError('Unexpected active feedback')
        stages[stage] = {}
        for i, method in enumerate(roles.VIEWS):
            scores = {k: evaluate(heads.get(method), i, rows, vectors, unseen=k == 'unseen',
                                  interactive=stage == 'full') for k, rows in sets.items()}
            stages[stage][method] = scores
            print(stage, method, {k: r['exact'] for k, r in scores.items()}, scores['unseen']['blocks'],
                  flush=True)
    if (stages['simple'] != stages['reverted'] or any(
            r['choice'] is not None for scores in stages['empty'].values()
            for split in scores.values() for r in split['rows'])):
        raise ValueError('Role rollback failed')
    sources = [Path(f) for f in [__file__, capture.__file__, roles.__file__, collector.__file__,
                                capture.audit.__file__, capture.audit.challenge.__file__,
                                capture.audit.revisions.__file__, *single.SOURCES]]
    sources.extend([source / 'sources.json', folder / 'roles.pt'])
    report = dict(format='spora-ui-roles-v1', synthetic=True, stages=stages, cases=sets,
                  sources={p.name: digest(p) for p in sources})
    path = folder / 'audit.json'
    if verify:
        if json.loads(path.read_bytes()) != report:
            raise ValueError('Role audit mismatch')
    else:
        with path.open('xb') as stream:
            stream.write(single.feedback.canonical_payload(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    run(args.folder, args.verify)
