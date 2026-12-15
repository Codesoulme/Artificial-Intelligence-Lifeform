"""Independently rescore saved control selections and outcomes without a GPU."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from scripts import audit_spora_ui_pending as pending


ui = pending.ui
spans = pending.spans


def check(condition):
    if not condition:
        raise ValueError('Inconsistent UI composition record')


def decode(record, direct):
    codes = ''
    if direct:
        trace = record['trace']
        check(1 <= len(trace) <= 3)
        for i, scores in enumerate(trace):
            check(set(scores) == set('ABCDX') and all(map(math.isfinite, scores.values())))
            code = max('ABCDX', key=scores.get)
            if code == 'X' or code in codes or i == 2:
                check(i + 1 == len(trace))
                return codes if code == 'X' else None
            codes += code
        raise ValueError('Unterminated control sequence')
    for r in record['trace']:
        check(math.isfinite(r['score']) and r['code'] in ui.CATALOG)
        if r['score'] > 0 and r['code'] not in codes:
            codes += r['code']
    return codes if len(codes) <= 2 else None


def rescore(rows, cases, direct=False):
    count = dict(first=0, clicked=0, revised=0)
    for row, (question, expected) in zip(rows, cases, strict=True):
        check(row['question'] == question and row['expected'] == expected)
        codes = decode(row['first'], direct)
        check(codes == row['first']['codes'])
        count['first'] += codes == expected
        for b, selected in zip(row['branches'], expected if codes == expected else '', strict=True):
            check(b['selected'] == selected and b['effect'] == ui.CATALOG[selected][2])
            check(b['result'] == {'A': [-9, -3, 0, 5, 7], 'B': [7, 5, 0, -3, -9],
                                  'C': [7, 5], 'D': [-3, -9]}[selected])
            remaining = ''.join(c for c in expected if c != selected)
            prediction = decode(b['revision'], direct)
            correct = prediction == remaining
            check(prediction == b['revision']['codes'] and remaining == b['expected'])
            check(b['correct'] is correct and b['events'] == (6 if correct and remaining else 4))
            count['clicked'] += 1
            count['revised'] += correct
    return count


def verify_pending(rows):
    keys = {(codes, code, flag) for _, codes in ui.CASES if len(codes) == 2
            for code in codes for flag in (False, True)}
    errors = []
    for r in rows:
        codes, clicked, applied = r['codes'], r['selected'], r['applied']
        keys.remove((codes, clicked, applied))
        expected = ''.join(c for c in codes if c != clicked or not applied)
        scores = r['scores']
        check(set(scores) == set(codes) and all(map(math.isfinite, scores.values())))
        choice = ''.join(c for c in codes if scores[c] > 0)
        correct = choice == expected and 0 not in scores.values()
        check(r['expected'] == expected and r['choice'] == choice and r['correct'] is correct)
        check(r['events'] == (6 if correct else 4))
        if not correct:
            errors.append((codes, clicked, applied))
    check(not keys)
    return errors


def verify(paths):
    direct, probe, revision = records = [json.loads(path.read_bytes()) for path in paths]
    for record, name, modules in zip(records, ('compose', 'spans', 'pending'),
                                     ((ui, ui.demo), (spans, ui, ui.demo), (pending, ui, spans)), strict=True):
        check(record['format'] == f'spora-ui-{name}-v1' and record['synthetic'] is True)
        check(record['base_sha256'] == direct['base_sha256'])
        for module in modules:
            path = Path(module.__file__)
            check(record['scripts'][path.name] == sha256(path.read_bytes()).hexdigest())
    result = {'direct': rescore(direct['rows'], ui.CASES, direct=True)}
    for group, dataset in [('explicit', ui.CASES), ('contrast', spans.EXTRA), ('alias', spans.PARAPHRASES)]:
        for mode in (['literal', 'learned', 'given_aliases'] if group == 'alias' else ['literal', 'learned']):
            name = group + '_' + mode
            result[name] = rescore(probe['rows'][name], dataset)
    result['pending_errors'] = verify_pending(revision['rows'])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs=3, type=Path)
    print(json.dumps(verify(parser.parse_args().paths)))
