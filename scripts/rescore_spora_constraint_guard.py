"""Apply the deterministic typed-state guard to stored constraint answers."""

import argparse
import copy
import json
from pathlib import Path

from spora.research_constraint_guard import guard_constraint_response
from spora.research_constraint_state import ConstraintState, check_response


def rescore(result, development):
    output = copy.deepcopy(result)
    preferences = {row['id']: row for row in development['preferences']}
    for row in output['rows']:
        preference = preferences[row['id']]
        state = ConstraintState()
        for item in preference['state']['active']:
            state.add(item['family'], item['value'])
        guarded = guard_constraint_response(row['response_answer'], state)
        failures = check_response(guarded, state)
        row['guarded_response_answer'] = guarded
        row['guarded_response_failures'] = failures
        row['guarded_response_passed'] = not failures
    output['guarded_response_passed'] = sum(
        row['guarded_response_passed'] for row in output['rows']
    )
    return output


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    result = json.loads(args.result.read_text(encoding='utf-8'))
    development = json.loads(args.development.read_text(encoding='utf-8'))
    output = rescore(result, development)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'raw_response_passed': output['response_passed'],
        'guarded_response_passed': output['guarded_response_passed'],
        'cases': output['cases'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('development', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())
