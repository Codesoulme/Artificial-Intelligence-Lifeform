"""Verify unknown names abstain before address selection."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

from scripts.deepseek_named_binding_probe import UNKNOWN
from scripts.deepseek_spora_runtime_chat import (
    attach_structural_selector,
    load_structural_free_chat,
)
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.internal_memory import observe_sourced


EXTRA_UNKNOWN = ('阿星', '小北')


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
    state = fresh_controlled_state(chat.organism)
    for key, value in enumerate(range(8)):
        state, decision = observe_sourced(
            chat.organism,
            state,
            key,
            value,
            'direct',
            1.0,
        )
        if not decision['current_write']:
            raise ValueError('Controlled state write rejected')
    chat.state = state
    names = tuple(dict.fromkeys((*UNKNOWN, *EXTRA_UNKNOWN)))
    rows = []
    for name in names:
        question = f'{name}现在的饮品是什么？'
        result = chat.structural_memory_answer(question)
        passed = (
            result.get('entity_known') is False
            and result.get('memory_known') is False
            and result.get('answer') is None
        )
        rows.append({
            'name': name,
            'question': question,
            'entity_known': result.get('entity_known'),
            'memory_known': result.get('memory_known'),
            'answer': result.get('answer'),
            'passed': passed,
        })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    result = {
        'format': 'spora-deepseek-structural-unknown-name-v1',
        'checkpoint': str(args.checkpoint),
        'selector': str(args.selector),
        'rows': rows,
        'passed': sum(row['passed'] for row in rows),
        'questions': len(rows),
        'limitations': [
            'Known-name registry is finite.',
            'Unknown names are matched against the current selector registry.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': result['passed'],
        'questions': result['questions'],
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
            / 'runs/research/deepseek-spora-structural-name-address-bridge-v2/selector.pt'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-unknown-name-v2.json'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if not 0 < args.memory_output_gain <= 256:
        parser.error('Unknown name settings are invalid')
    run(args)
