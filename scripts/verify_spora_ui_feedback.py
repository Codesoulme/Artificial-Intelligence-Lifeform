"""Recount decisions and paired UI regressions from a local research record."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from scripts import audit_spora_ui_feedback as audit


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def verify_scores(rows, predictions):
    for r, p in zip(rows, predictions, strict=True):
        mode, action = p['mode_score'], p['action_score']
        require(math.isfinite(mode) and math.isfinite(action), 'Non-finite score')
        button = r['buttons'][int(action < 0)] if action else None
        require(p['action'] == button, 'Button does not match score')
        require(p['choice'] == ('文字' if mode <= 0 else button), 'Choice does not match scores')


def verify(parent, record):
    probe = audit.probe
    require(record['format'] == 'spora-ui-feedback-v3' and record['simulated'] is True,
            'Expected simulated v3 record')
    require(record['base_sha256'] == parent['base_sha256'], 'Wrong backbone')
    require(record['script_sha256'] == digest(audit.__file__), 'Changed feedback script')
    require(parent['scripts'][Path(probe.__file__).name] == digest(probe.__file__), 'Changed readout')
    rows = record['rows']
    expected = probe.dataset()
    require(parent['rows'] == expected, 'Wrong parent cases')
    require([p['choice'] for p in parent['results']['21']] ==
            [p['choice'] for p in record['before'][:len(expected)]], 'Parent mismatch')
    expected += list(probe.requests('transfer', audit.TRANSFER)) + list(probe.requests('unseen', audit.UNSEEN))
    conditions = {'errors_only': (), 'unrelated': audit.CONTROLS, 'opposites': audit.OPPOSITES}
    if record['neutral_question'] == 'N/A':
        expected += list(probe.requests('fresh', audit.FRESH))
        conditions.update(centered=(), centered_errors=())
    require(rows == expected, 'Unexpected case or split')
    require(len({probe.normalize(r['question']) for r in rows}) == len(rows), 'Repeated request')
    require(set(record['results']) == set(conditions) == set(record['summary']), 'Missing condition')
    verify_scores(rows, record['before'])
    verify_scores([dict(r, buttons=r['buttons'][::-1]) for r in rows], record['reversed'])
    for p, q in zip(record['before'], record['reversed'], strict=True):
        require(p['choice'] == q['choice'] and p['action'] == q['action'], 'Order instability')
    for name, extra in conditions.items():
        run = record['results'][name]
        active = () if name == 'centered' else audit.CORRECTIONS + extra
        require(run['simulated_feedback'] == list(active), 'Unexpected feedback')
        verify_scores(rows, run['after'])
        rollback = record['results']['centered']['after'] if name.startswith('centered') else record['before']
        require(run['restored'] == rollback and record['rollback_exact'] is True, 'Rollback mismatch')
        groups = {}
        for r, p, q in zip(rows, record['before'], run['after'], strict=True):
            if r['split'] == 'train':
                continue
            group = 'extra_training' if r['case'] in extra else (
                'corrected' if r['case'] in audit.CORRECTIONS else r['split'])
            if r['case'] in active:
                require(r['split'] in {'old', 'new'}, 'Evaluation leakage')
            groups.setdefault(group, []).append((r['case'], p['choice'] == r['expected'],
                                                 q['choice'] == r['expected']))
        counts = {k: {'n': len(g), 'before': sum(a for _, a, b in g), 'after': sum(b for _, a, b in g),
                      'fixed': [i for i, a, b in g if b and not a],
                      'lost': [i for i, a, b in g if a and not b]} for k, g in groups.items()}
        require(counts == record['summary'][name], 'Recount mismatch')
    return {'requests': len(rows), 'conditions': len(conditions), 'scope': 'saved score checks only'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('record', type=Path)
    options = parser.parse_args()
    data = json.loads(options.record.read_text(encoding='utf-8'))
    require(data['parent_sha256'] == digest(options.parent), 'Parent digest mismatch')
    print(json.dumps(verify(json.loads(options.parent.read_text(encoding='utf-8')), data)))
