"""Evaluate canonical and alias entity surfaces with a fresh structural state."""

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
from spora.internal_memory import observe_sourced
from spora.structural_entities import ALIASES, KEYS, NAMES
from spora.value_vocabulary import VALUE_WORDS


QUESTION_TEMPLATE = '{name}此刻记录了什么饮品？'
UNKNOWN_QUESTIONS = (
    '阿松此刻记录了什么饮品？',
    '小琳此刻记录了什么饮品？',
    '小林的朋友此刻喝什么？',
    "Xiaolin's friend now drinks what?",
    'Xiaolinger此刻喝什么？',
)


def controlled_state(organism):
    state = fresh_controlled_state(organism)
    for index, (name, key) in enumerate(zip(NAMES, KEYS, strict=True)):
        state, decision = observe_sourced(
            organism,
            state,
            key,
            index,
            'direct',
            1.0,
        )
        if not decision['current_write']:
            raise ValueError(f'Controlled alias write rejected for {name}')
    return state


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
    chat.state = controlled_state(chat.organism)
    rows = []
    surfaces = []
    for index, (name, key) in enumerate(zip(NAMES, KEYS, strict=True)):
        surfaces.append((name, name, key, index))
        surfaces.extend(
            (name, alias, key, index)
            for alias in ALIASES[name]
        )
    for canonical, surface, key, value in surfaces:
        question = QUESTION_TEMPLATE.format(name=surface)
        result = chat.structural_memory_answer(
            question,
            max_new_tokens=args.max_new_tokens,
        )
        expected = VALUE_WORDS[value]
        passed = (
            result.get('entity_known') is True
            and result.get('memory_known') is True
            and result.get('predicted_key') == key
            and result.get('memory_value') == expected
            and expected in (result.get('answer') or '')
        )
        rows.append({
            'canonical': canonical,
            'surface': surface,
            'expected_key': key,
            'expected': expected,
            'question': question,
            'result': result,
            'passed': passed,
        })
        print(json.dumps({
            'surface': surface,
            'predicted_key': result.get('predicted_key'),
            'memory_value': result.get('memory_value'),
            'passed': passed,
        }, ensure_ascii=False), flush=True)
    for question in UNKNOWN_QUESTIONS:
        result = chat.structural_memory_answer(
            question,
            max_new_tokens=args.max_new_tokens,
        )
        passed = (
            result.get('entity_known') is False
            and result.get('memory_known') is False
            and result.get('answer') is None
        )
        rows.append({
            'canonical': None,
            'surface': None,
            'expected_key': None,
            'expected': None,
            'question': question,
            'result': result,
            'passed': passed,
        })
        print(json.dumps({
            'question': question,
            'entity_known': result.get('entity_known'),
            'passed': passed,
        }, ensure_ascii=False), flush=True)
    result = {
        'format': 'spora-deepseek-structural-alias-names-v2',
        'checkpoint': str(args.checkpoint),
        'selector': str(args.selector),
        'rows': rows,
        'passed': sum(row['passed'] for row in rows),
        'questions': len(rows),
        'limitations': [
            'All finite registered aliases are evaluated.',
            'Only one held wording is used for each surface.',
            'Relational phrases are rejected by explicit finite patterns.',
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
            / 'runs/research/deepseek-spora-structural-name-address-bridge-v3/selector.pt'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-alias-names-v2.json'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if not 0 < args.memory_output_gain <= 256:
        parser.error('Alias evaluation gain is invalid')
    if not 1 <= args.max_new_tokens <= 256:
        parser.error('Alias evaluation token limit is invalid')
    run(args)
