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
from spora.qwen_response_budget import duplicate_heading_pairs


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


def prioritize_missing_eos(scenarios, path):
    counts = Counter()
    for line_number, line in enumerate(
        Path(path).read_text(encoding='utf-8').splitlines(),
        1,
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        scenario = row.get('scenario')
        flags = row.get('flags')
        if not isinstance(scenario, str) or not isinstance(flags, dict):
            raise ValueError(f'Invalid prior review row at line {line_number}')
        if flags.get('missing_eos'):
            counts[scenario] += 1
    return sorted(
        scenarios,
        key=lambda row: (-counts[row['group']], row['group']),
    )


def select_scenario_ids(scenarios, scenario_ids):
    if not scenario_ids:
        return scenarios
    wanted = set(scenario_ids)
    selected = [
        scenario
        for scenario in scenarios
        if scenario['group'] in wanted
    ]
    missing = wanted - {scenario['group'] for scenario in selected}
    if missing:
        raise ValueError(
            'Unknown scenario ids: ' + ', '.join(sorted(missing))
        )
    return selected


def load_review_rows(path):
    rows = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding='utf-8').splitlines(),
        1,
    ):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row.get('scenario'), str):
            raise ValueError(f'Invalid review row at line {line_number}')
        if type(row.get('turn')) is not int:
            raise ValueError(f'Invalid review turn at line {line_number}')
        rows.append(row)
    return rows


def latest_rows_for_scenarios(rows, scenarios):
    latest = {
        row['id']: row
        for row in rows
        if 'id' in row
    }
    result = []
    for scenario in scenarios:
        for turn_index in range(1, len(scenario['turns']) + 1):
            row_id = f"{scenario['group']}:{turn_index}"
            if row_id in latest:
                result.append(latest[row_id])
    return result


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
        'duplicate_headings': bool(duplicate_heading_pairs(answer)),
    }


def run(args):
    if args.output.exists() and not args.resume:
        raise FileExistsError('Preserve the previous review run')
    queue = args.output / 'review-queue.jsonl'
    existing_rows = []
    if args.resume:
        if not queue.exists():
            raise FileNotFoundError('Resume requires review-queue.jsonl')
        existing_rows = load_review_rows(queue)
    else:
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
    if args.prioritize_missing_eos is not None:
        scenarios = prioritize_missing_eos(
            scenarios,
            args.prioritize_missing_eos,
        )
    scenarios = select_scenario_ids(scenarios, args.scenario_id)
    if args.limit_scenarios is not None:
        scenarios = scenarios[:args.limit_scenarios]
    total_scenarios = len(scenarios)
    total_turns = sum(len(row['turns']) for row in scenarios)
    if total_scenarios < args.minimum_scenarios:
        raise ValueError('Too few valid WildChat scenarios')
    if total_turns < args.minimum_turns:
        raise ValueError('Too few valid WildChat turns')
    all_scenarios = list(scenarios)
    if args.resume:
        completed = {
            row['scenario']
            for row in existing_rows
            if type(row.get('turn')) is int
            and any(
                row['scenario'] == scenario['group']
                and row['turn'] >= len(scenario['turns'])
                for scenario in scenarios
            )
        }
        scenarios = [
            scenario
            for scenario in scenarios
            if scenario['group'] not in completed
        ]
    code_sha256 = {
        'runner': digest(Path(__file__)),
        'chat': digest(Path(__file__).with_name('spora_qwen_chat.py')),
        'reasoning_controls': digest(
            Path(__file__).resolve().parents[1]
            / 'spora/research_reasoning_controls.py'
        ),
    }
    manifest = args.output / 'scenarios.json'
    if not args.resume:
        manifest.write_text(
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
        answer_mode=args.answer_mode,
        json=True,
    )
    chat = load_chat(chat_args)
    rows = list(existing_rows)
    started = perf_counter()
    mode = 'a' if args.resume else 'x'
    with queue.open(mode, encoding='utf-8', buffering=1) as output:
        for scenario_index, scenario in enumerate(scenarios, 1):
            chat.reset()
            for turn_index, turn in enumerate(scenario['turns'], 1):
                try:
                    result = chat.turn(turn['question'])
                    answer = result['answer']
                    source = result['source']
                    generation_eos = result.get('generation_eos')
                    generation_limit = result.get('generation_limit')
                    generation_segments = result.get('generation_segments')
                    generation_total_limit = result.get(
                        'generation_total_limit'
                    )
                    generation_expected_segments = result.get(
                        'generation_expected_segments'
                    )
                    generation_requested_characters = result.get(
                        'generation_requested_characters'
                    )
                    generation_target_characters = result.get(
                        'generation_target_characters'
                    )
                    generation_target_reached = result.get(
                        'generation_target_reached'
                    )
                    generation_visible_characters = result.get(
                        'generation_visible_characters'
                    )
                    generation_retry_count = result.get(
                        'generation_retry_count', 0
                    )
                    generation_repetition_guard_count = result.get(
                        'generation_repetition_guard_count', 0
                    )
                    generation_quality_failure = result.get(
                        'generation_quality_failure', False
                    )
                    staged = result.get('staged', False)
                    error = None
                except Exception as failure:
                    answer = ''
                    source = 'error'
                    generation_eos = None
                    generation_limit = None
                    generation_segments = None
                    generation_total_limit = None
                    generation_expected_segments = None
                    generation_requested_characters = None
                    generation_target_characters = None
                    generation_target_reached = None
                    generation_visible_characters = None
                    generation_retry_count = 0
                    generation_repetition_guard_count = 0
                    generation_quality_failure = False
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
                    'generation_limit': generation_limit,
                    'generation_segments': generation_segments,
                    'generation_total_limit': generation_total_limit,
                    'generation_expected_segments': (
                        generation_expected_segments
                    ),
                    'generation_requested_characters': (
                        generation_requested_characters
                    ),
                    'generation_target_characters': (
                        generation_target_characters
                    ),
                    'generation_target_reached': generation_target_reached,
                    'generation_visible_characters': (
                        generation_visible_characters
                    ),
                    'generation_retry_count': generation_retry_count,
                    'generation_repetition_guard_count': (
                        generation_repetition_guard_count
                    ),
                    'generation_quality_failure': generation_quality_failure,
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
    report_rows = latest_rows_for_scenarios(rows, all_scenarios)
    flag_counts = Counter(
        name
        for row in report_rows
        for name, value in row['flags'].items()
        if value
    )
    report = {
        'format': 'spora-qwen-wildchat-review-result-v1',
        'scenarios': total_scenarios,
        'turns': len(report_rows),
        'errors': sum(row['error'] is not None for row in report_rows),
        'missing_eos': sum(
            row['generation_eos'] is False
            for row in report_rows
        ),
        'auto_continued': sum(
            (row['generation_segments'] or 1) > 1
            for row in report_rows
        ),
        'explicit_length_turns': sum(
            row['generation_requested_characters'] is not None
            for row in report_rows
        ),
        'under_target_length': sum(
            row['generation_target_reached'] is False
            for row in report_rows
        ),
        'meta_retry_attempts': sum(
            row['generation_retry_count'] > 0
            for row in report_rows
        ),
        'repetition_guard_attempts': sum(
            row['generation_repetition_guard_count'] > 0
            for row in report_rows
        ),
        'quality_failures': sum(
            row['generation_quality_failure']
            for row in report_rows
        ),
        'flag_counts': dict(flag_counts),
        'code_sha256': code_sha256,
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
    parser.add_argument(
        '--answer-mode',
        choices=('free', 'guided'),
        default='free',
    )
    parser.add_argument('--minimum-scenarios', type=int, default=60)
    parser.add_argument('--minimum-turns', type=int, default=300)
    parser.add_argument('--limit-scenarios', type=int)
    parser.add_argument(
        '--prioritize-missing-eos',
        type=Path,
        help='Order scenarios by failures in a previous review-queue.jsonl.',
    )
    parser.add_argument(
        '--scenario-id',
        action='append',
        help='Run only the exact scenario id; may be repeated.',
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume an existing run, rerunning only incomplete scenarios.',
    )
    options = parser.parse_args()
    if options.limit_scenarios is not None and options.limit_scenarios < 1:
        parser.error('--limit-scenarios must be positive')
    run(options)
