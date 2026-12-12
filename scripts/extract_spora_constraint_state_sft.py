"""Extract standalone constraint-state summarization examples."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def extract(payload):
    rows = []
    for dialogue in payload['training']:
        if len(dialogue) == 1:
            question, answer = dialogue[0]
            if question.startswith('阅读下面的对话，只输出当前约束状态 JSON'):
                rows.append(dialogue)
        elif len(dialogue) >= 6:
            # Keep both the first and final state summaries from the primary trajectory.
            rows.append([dialogue[1]])
            rows.append([dialogue[5]])
    return {
        'format': 'spora-state-summary-sft-v1',
        'scope': 'Standalone dialogue-prefix to typed-state examples extracted from project-authored constraint trajectories.',
        'source_split': payload['split'],
        'training': rows,
        'counts': {'dialogues': len(rows), 'pairs': len(rows)},
    }


def main(args):
    data = json.loads(args.input.read_text(encoding='utf-8'))
    result = extract(data)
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
