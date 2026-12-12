"""Rescore stored chat answers with a newer criteria file without generation."""

import argparse
import copy
import json
from pathlib import Path
import re


def rescore(result, data):
    output = copy.deepcopy(result)
    scenarios = {scenario['name']: scenario for scenario in data['scenarios']}
    if set(output['rollouts']) != set(scenarios):
        raise ValueError('Stored rollout names do not match the scoring suite')
    checked = passed = 0
    for name, scenario in scenarios.items():
        stored_turns = output['rollouts'][name]
        if len(stored_turns) != len(scenario['turns']):
            raise ValueError(f'Turn count changed for {name}')
        for stored, expected in zip(stored_turns, scenario['turns'], strict=True):
            if stored['question'] != expected['question']:
                raise ValueError(f'Question changed for {name}')
            stored['required'] = expected.get('required', [])
            stored['forbidden'] = expected.get('forbidden', [])
            if stored['required'] or stored['forbidden']:
                checked += 1
                stored['passed'] = bool(
                    stored['eos']
                    and all(re.search(pattern, stored['answer']) for pattern in stored['required'])
                    and all(not re.search(pattern, stored['answer']) for pattern in stored['forbidden'])
                )
                passed += stored['passed']
    output['summary']['checked_turns'] = checked
    output['summary']['checked_passed'] = passed
    return output


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    result = json.loads(args.result.read_text(encoding='utf-8'))
    data = json.loads(args.data.read_text(encoding='utf-8'))
    output = rescore(result, data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output['summary'], ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())
