"""Extract state-conditioned response examples from constraint trajectories."""

import argparse
import json
from pathlib import Path


def extract(payload):
    rows = []
    for dialogue in payload['training']:
        if len(dialogue) == 1:
            question, _ = dialogue[0]
            if question.startswith('当前约束状态：'):
                rows.append(dialogue)
        elif len(dialogue) >= 6 and dialogue[-1][0].startswith('当前约束状态：'):
            rows.append([dialogue[-1]])
    return {
        'format': 'spora-constraint-response-sft-v1',
        'scope': 'Explicit typed-state to constrained-response examples extracted from project-authored trajectories.',
        'source_split': payload['split'],
        'training': rows,
        'counts': {'dialogues': len(rows), 'pairs': len(rows)},
    }


def main(args):
    payload = json.loads(args.input.read_text(encoding='utf-8'))
    result = extract(payload)
    if args.output.exists() and not args.force:
        raise FileExistsError(args.output)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(result['counts'], ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--force', action='store_true')
    main(parser.parse_args())
