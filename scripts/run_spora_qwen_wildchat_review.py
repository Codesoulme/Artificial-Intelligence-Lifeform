"""Run the Qwen SPORA chat on a deterministic WildChat development review."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

from scripts.spora_qwen_chat import (
    DEFAULT_BASE,
    DEFAULT_BASE_SHA256,
    DEFAULT_CHECKPOINT,
    load_chat,
    prepare_profile,
)
from spora.conversation_metrics import repetition_metrics


def load_groups(path):
    groups = {}
    for line_number, line in enumerate(
        Path(path).read_text(encoding='utf-8').splitlines(),
        1,
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        group = row.get('group')
        messages = row.get('messages')
        if not isinstance(group, str) or not isinstance(messages, list):
            raise ValueError(f'Invalid WildChat row at line {line_number}')
        previous = groups.get(group)
        if previous is None or len(messages) > len(previous['messages']):
            groups[group] = row
    return groups


def valid_groups(groups):
    rows = []
    for group, row in sorted(groups.items()):
        messages = row['messages']
        if not messages:
            continue
        valid = True
        for message in messages:
            if (
                not isinstance(message, dict)
                or message.get('role') not in {'user', 'assistant'}
                or not isinstance(message.get('content'), str)
            ):
                valid = False
                break
            if (
                message['role'] == 'user'
                and not 0 < len(message['content']) <= 512
            ):
                valid = False
                break
        if valid:
            rows.append({'group': group, **row})
    return rows


def scenario_messages(messages):
    pending = None
    result = []
    for message in messages:
        if message['role'] == 'user':
            pending = {
                'question': message['content'],
                'reference_answer': None,
            }
            result.append(pending)
        elif pending is not None and pending['reference_answer'] is None:
            pending['reference_answer'] = message['content']
            pending = None
    return result


def digest(path):
    result = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def answer_flags(answer, generation_eos=None, staged=False):
    metrics = repetition_metrics(answer)
    return {
        'empty': not bool(answer.strip()),
        'obvious_repetition': bool(
            metrics['obvious_loop']
            or metrics['repeated_4gram_fraction'] >= .6
        ),
        'long': len(answer) > 1_500,
        'replacement_character': '\ufffd' in answer,
        'missing_eos': generation_eos is False,
        'staged': bool(staged),
        'silent_truncation': generation_eos is False and not staged,
    }


def run(args):
    if args.output.exists():
        raise FileExistsError('Preserve the previous review run')
    args.output.mkdir(parents=True)
    groups = valid_groups(load_groups(args.input))
    scenarios = []
    for row in groups:
        turns = scenario_messages(row['messages'])
        if turns:
            scenarios.append({
                'group': row['group'],
                'identity': row.get('identity'),
                'turns': turns,
            })
    if args.limit_scenarios is not None:
        scenarios = scenarios[:args.limit_scenarios]
    if len(scenarios) < args.minimum_scenarios:
        raise ValueError('Too few valid WildChat scenarios')
    turns = sum(len(row['turns']) for row in scenarios)
    if turns < args.minimum_turns:
        raise ValueError('Too few valid WildChat turns')
    (args.output / 'scenarios.json').write_text(
        json.dumps({
            'format': 'spora-qwen-wildchat-review-v1',
            'source': str(args.input),
            'scope': 'Development review; not training data and not a gold-answer set.',
            'scenarios': scenarios,
        }, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    profile = args.output / 'profile'
    prepare_profile(args.checkpoint, profile)
    chat_args = SimpleNamespace(
        base_dir=args.base_dir,
        base_sha256=args.base_sha256,
        checkpoint=args.checkpoint,
        profile=profile,
        memory_mode='off',
        max_new_tokens=args.max_new_tokens,
        json=True,
    )
    chat = load_chat(chat_args)
    rows = []
    queue = args.output / 'review-queue.jsonl'
    started = perf_counter()
    with queue.open('x', encoding='utf-8', buffering=1) as output:
        for scenario_index, scenario in enumerate(scenarios, 1):
            chat.reset()
            for turn_index, turn in enumerate(scenario['turns'], 1):
                try:
                    result = chat.turn(turn['question'])
                    answer = result['answer']
                    source = result['source']
                    generation_eos = result.get('generation_eos')
                    staged = result.get('staged', False)
                    error = None
                except Exception as failure:
                    answer = ''
                    source = 'error'
                    generation_eos = None
                    staged = False
                    error = str(failure)
                row = {
                    'id': f"{scenario['group']}:{turn_index}",
                    'scenario': scenario['group'],
                    'turn': turn_index,
                    'question': turn['question'],
                    'answer': answer,
                    'reference_answer': turn['reference_answer'],
                    'source': source,
                    'generation_eos': generation_eos,
                    'staged': staged,
                    'error': error,
                    'flags': answer_flags(answer, generation_eos, staged),
                }
                rows.append(row)
                output.write(json.dumps(row, ensure_ascii=False) + '\n')
                output.flush()
            if scenario_index % 10 == 0:
                print({
                    'scenarios': scenario_index,
                    'turns': len(rows),
                    'seconds': round(perf_counter() - started, 1),
                }, flush=True)
    flag_counts = Counter(
        name
        for row in rows
        for name, value in row['flags'].items()
        if value
    )
    report = {
        'format': 'spora-qwen-wildchat-review-result-v1',
        'scenarios': len(scenarios),
        'turns': len(rows),
        'errors': sum(row['error'] is not None for row in rows),
        'missing_eos': sum(
            row['generation_eos'] is False
            for row in rows
        ),
        'flag_counts': dict(flag_counts),
        'code_sha256': {
            'runner': digest(Path(__file__)),
            'chat': digest(Path(__file__).with_name('spora_qwen_chat.py')),
            'reasoning_controls': digest(
                Path(__file__).resolve().parents[1]
                / 'spora/research_reasoning_controls.py'
            ),
        },
        'sources': {
            'input': str(args.input),
            'base_dir': str(args.base_dir),
            'base_sha256': args.base_sha256,
            'checkpoint': str(args.checkpoint),
        },
        'seconds': perf_counter() - started,
        'limitations': [
            'No human semantic approval is provided.',
            'Reference answers are untrusted WildChat outputs, not gold answers.',
            'Automatic flags cover only empty, repetition, length and replacement characters.',
        ],
    }
    (args.output / 'result.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'input',
        type=Path,
        nargs='?',
        default=Path('runs/wildchat-chinese-candidate-v3/development.jsonl'),
    )
    parser.add_argument(
        'output',
        type=Path,
        nargs='?',
        default=Path('runs/research/spora-qwen-wildchat-open-v1'),
    )
    parser.add_argument('--base-dir', type=Path, default=DEFAULT_BASE)
    parser.add_argument('--base-sha256', default=DEFAULT_BASE_SHA256)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--max-new-tokens', type=int, default=192)
    parser.add_argument('--minimum-scenarios', type=int, default=60)
    parser.add_argument('--minimum-turns', type=int, default=300)
    parser.add_argument('--limit-scenarios', type=int)
    options = parser.parse_args()
    if options.limit_scenarios is not None and options.limit_scenarios < 1:
        parser.error('--limit-scenarios must be positive')
    run(options)
