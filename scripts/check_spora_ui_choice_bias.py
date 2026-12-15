"""Detect a constant binary decision policy even when its aggregate score is 50%."""

import argparse
import json
from pathlib import Path


POLICIES = {(0, 1): 'stay', (1, 0): 'switch', (0, 0): 'first', (1, 1): 'second'}


def profile(cases, outcomes):
    pairs = {}
    for case, result in zip(cases, outcomes, strict=True):
        previous, target, selected = case['previous'], case['expected'], result['choice']
        pair = pairs.setdefault(case['question'], {})
        values = [previous, target] if selected is None else [previous, target, selected]
        if (any(type(x) is not int or x not in (0, 1) for x in values)
                or previous in pair or result['correct'] is not (selected == target)):
            raise ValueError('Invalid interaction or score')
        pair[previous] = target, selected
    required = {name: 0 for name in POLICIES.values()}
    predicted = dict(required, incomplete=0)
    exact = both = 0
    for pair in pairs.values():
        if set(pair) != {0, 1}:
            raise ValueError('Missing opposite history')
        truth, actual = zip(pair[0], pair[1], strict=True)
        required[POLICIES[truth]] += 1
        predicted[POLICIES.get(actual, 'incomplete')] += 1
        both += truth == actual
        exact += sum(t == a for t, a in pair.values())
    # Relative and explicit sections may differ in size; each has two balanced targets.
    if (not all(required.values()) or required['stay'] != required['switch']
            or required['first'] != required['second']):
        raise ValueError('Require balanced decision policies')
    constant = next((k for k, count in predicted.items() if count == len(pairs)), None)
    return dict(exact=exact, both=both, policies=predicted, constant=constant)


def check(report):
    if report['format'] != 'spora-ui-roles-v1':
        raise ValueError('Unexpected role report')
    result = {}
    for stage, methods in report['stages'].items():
        result[stage] = {}
        for name, splits in methods.items():
            result[stage][name] = {}
            for key, cases in report['cases'].items():
                batch = splits[key]
                counts = profile(cases, batch['rows'])
                if batch['exact'] != counts['exact']:
                    raise ValueError('Inconsistent split total')
                result[stage][name][key] = counts
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    profiles = check(json.loads(parser.parse_args().report.read_bytes()))
    for stage in ('simple', 'full'):
        for method, groups in profiles[stage].items():
            print(stage, method, groups['unseen'])
            for split, counts in groups.items():
                if counts['constant']:
                    print('Constant policy:', split, counts['constant'])
