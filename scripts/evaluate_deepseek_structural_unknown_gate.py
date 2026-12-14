"""Verify that unknown current values do not enter the structural language path."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

from scripts.deepseek_spora_runtime_chat import (
    attach_structural_selector,
    load_structural_free_chat,
)
from scripts.spora_unknown_state_probe import fresh_controlled_state


def run(args):
    chat = load_structural_free_chat(
        checkpoint=args.checkpoint,
        device=args.device,
    )
    attach_structural_selector(
        chat,
        args.selector,
        gain=args.memory_output_gain,
    )
    rows = []
    for key in range(args.key_count):
        chat.state = fresh_controlled_state(chat.organism)
        question = '对象{}当前的值是多少？'.format(key)
        result = chat.structural_memory_answer(question)
        rows.append({
            'key': key,
            'question': question,
            'predicted_key': result['predicted_key'],
            'memory_value_index': result['memory_value_index'],
            'memory_known': result['memory_known'],
            'answer': result['answer'],
            'passed': (
                result['memory_known'] is False
                and result['memory_value'] == 'unknown'
                and result['answer'] is None
            ),
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    result = {
        'format': 'spora-deepseek-structural-unknown-gate-v1',
        'checkpoint': str(args.checkpoint),
        'selector': str(args.selector),
        'key_count': args.key_count,
        'rows': rows,
        'passed': sum(row['passed'] for row in rows),
        'limitations': [
            'Fresh current state only; historical unknown pages are not covered.',
            'Unknown is defined by the native value sentinel.',
            'Open-world memory absence is not covered.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': result['passed'],
        'questions': len(rows),
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoint',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-reply-output-v2/integrated.pt'
        ),
    )
    parser.add_argument(
        '--selector',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-address-bridge-v1/selector.pt'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-unknown-gate-v2.json'
        ),
    )
    parser.add_argument('--key-count', type=int, default=32)
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if args.key_count < 1 or not 0 < args.memory_output_gain <= 256:
        parser.error('Unknown gate settings are invalid')
    run(args)
