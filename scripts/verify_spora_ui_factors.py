"""Recompute synthetic UI factor metrics and isolate compensating errors."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from scripts import audit_spora_ui_semantics as semantics


def read(path, kind):
    record = json.loads(path.read_bytes())
    if record['format'] != f'spora-ui-{kind}-v1' or record['synthetic'] is not True:
        raise ValueError('Unexpected input')
    return record


def check(condition):
    if not condition:
        raise ValueError('Inconsistent experiment record')


def winner(margin, pair):
    check(math.isfinite(margin))
    return pair[0] if margin > 0 else pair[1] if margin < 0 else None


def result(match):
    check(match['difference'] == match['forward'] - match['reverse'])
    return winner(match['difference'], (0, 1))


def verify_decisions(record):
    factors = semantics.factors
    source = json.loads(json.dumps(list(factors.cases())))
    rows = record['rows']
    totals = {}
    intents = {}
    for expected, row in zip(source, rows, strict=True):
        check(all(row[k] == v for k, v in expected.items()))
        opposite = winner(row['observed'], tuple(reversed(row['states'])))
        effects = dict(zip(row['states'], row['buttons'] if row['mapping'] > 0
                           else reversed(row['buttons']), strict=True))
        action = effects.get(opposite) if row['mapping'] else None
        choice = winner(row['intent'], (action, factors.probe.TEXT))
        check(action == row['action'] and choice == row['choice'])
        if row['split'] in ('dev', 'new'):
            prediction = winner(row['intent'], (True, False))
            pair = (prediction, row['change'])
            check(intents.setdefault(row['request'], pair) == pair)
        counts = totals.setdefault(row['split'], [0, 0, 0, 0])
        counts[0] += 1
        counts[1] += row['direct'] == row['expected']
        counts[2] += choice == row['expected']
        counts[3] += bool(row['change'] and row['mapping'] and effects[row['states'][1-row['state']]] == row['expected'])
    for split, counts in totals.items():
        check(counts == [record['summary'][split][k] for k in ('n', 'direct', 'factored', 'mapping')])
    return dict(counts=totals, intent_n=len(intents),
                intent_errors=[q for q, (pred, truth) in intents.items() if pred != truth])


def verify_semantics(record):
    intents = record['intents']
    expected = [item for pair in semantics.factors.TEST for item in enumerate(pair)]
    for r, (k, prompt) in zip(intents, expected, strict=True):
        check((r['change'], r['request']) == (k, prompt))
    correct = [r for r in intents if result(r['match']) == r['change']]
    keep = sum(r['change'] == 0 for r in correct)
    change = len(correct) - keep
    summary = {'intent_keep': keep, 'intent_change': change}
    for split, controls in [('previous', semantics.factors.NEW), ('fresh', semantics.FRESH)]:
        catalog = {name: (list(b), list(s), p) for name, b, s, p in controls}
        check(len(record['rows'][split]) == 4 * len(catalog))
        for kind in ('literal', 'paraphrase'):
            rows = [r for r in record['rows'][split] if r['kind'] == kind]
            check(len(rows) == 2 * len(controls))
            check({(r['case'], r['state']) for r in rows} == {(name, i) for name in catalog for i in (0, 1)})
            matched = passed = 0
            cancellation = []
            for r in rows:
                buttons, states, paraphrases = catalog[r['case']]
                i = r['state']
                check(r['buttons'] == buttons and r['states'] == states)
                check(r['observation'] == (states if kind == 'literal' else paraphrases)[i])
                state = result(r['match'])
                matched += state == i
                order = winner(r['mapping'], ((0, 1), (1, 0)))
                action = order[1-state] if order and state is not None else None
                check(action == r['target'])
                if action == 1-i:
                    if state == i:
                        passed += 1
                    else:
                        cancellation.append([r['case'], i])
            key = split + '_' + kind
            saved = record['summary'][key]
            check(saved['paired'] == matched and saved['action'] == passed + len(cancellation))
            check(saved['joint'] == len(rows) * keep + saved['action'] * change)
            summary[key] = dict(consistent_action=passed, cancellation=cancellation,
                                consistent_joint=len(rows) * keep + passed * change)
    return summary


def verify(first, second):
    a, b = read(first, 'factors'), read(second, 'semantics')
    check(a['base_sha256'] == b['base_sha256'])
    factors = semantics.factors
    for record, modules in ((a, [factors, factors.wording, factors.transition, factors.probe]),
                            (b, [semantics, factors])):
        for module in modules:
            path = Path(module.__file__)
            check(record['scripts'][path.name] == sha256(path.read_bytes()).hexdigest())
    return {'factors': verify_decisions(a), 'semantics': verify_semantics(b)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.first, args.second)))
