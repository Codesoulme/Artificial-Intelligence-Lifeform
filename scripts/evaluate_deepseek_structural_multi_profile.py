"""Verify multi-address writes, correction history and fresh-process reload."""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts.deepseek_spora_runtime_chat import (
    attach_structural_selector,
    load_structural_free_chat,
    prepare_structural_profile,
)
from spora.structural_entities import KEYS, NAMES
from spora.value_vocabulary import VALUE_WORDS


WRITES = (
    (KEYS[0], 1, 'direct'),
    (KEYS[1], 6, 'direct'),
    (KEYS[2], 7, 'direct'),
    (KEYS[0], 2, 'direct'),
)
QUESTIONS = (
    (f'{NAMES[0]}当前的值是多少？', 'current', KEYS[0], VALUE_WORDS[2]),
    (f'{NAMES[0]}之前的值是多少？', 'past', KEYS[0], VALUE_WORDS[1]),
    (f'{NAMES[0]}更新后的值是多少？', 'later', KEYS[0], VALUE_WORDS[2]),
    (f'{NAMES[1]}现在记录的饮品是什么？', 'current', KEYS[1], VALUE_WORDS[6]),
    (f'{NAMES[2]}现在记录的饮品是什么？', 'current', KEYS[2], VALUE_WORDS[7]),
    ('Xiaolin当前的值是多少？', 'current', KEYS[0], VALUE_WORDS[2]),
    ('对象7当前的值是多少？', 'current', 7, None),
    ('阿松现在的饮品是什么？', None, None, None),
)


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_profile(args):
    prepare_structural_profile(args.checkpoint, args.profile)
    chat = load_structural_free_chat(
        checkpoint=args.profile,
        device=args.device,
        journal=True,
    )
    attach_structural_selector(
        chat,
        args.selector,
        gain=args.memory_output_gain,
    )
    writes = []
    for key, value, source in WRITES:
        decision = chat.observe_sourced(
            key,
            value,
            source,
            1.0,
        )
        writes.append({
            'key': key,
            'value': value,
            'word': VALUE_WORDS[value],
            'source': source,
            'decision': decision,
            'state_cursor': chat.state.cursor,
            'pages': len(chat.state.pages),
            'checkpoint_sha256': file_sha(args.profile),
            'journal_sha256': file_sha(chat.structural_journal_path),
            'journal_events': chat.structural_journal_events,
        })
    summary = {
        'writes': writes,
        'state_cursor': chat.state.cursor,
        'pages': len(chat.state.pages),
        'checkpoint_sha256': file_sha(args.profile),
        'journal': str(chat.structural_journal_path),
        'journal_sha256': file_sha(chat.structural_journal_path),
        'journal_events': chat.structural_journal_events,
    }
    del chat
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def read_profile(args):
    chat = load_structural_free_chat(
        checkpoint=args.child_profile,
        device=args.device,
        journal=True,
    )
    attach_structural_selector(
        chat,
        args.selector,
        gain=args.memory_output_gain,
    )
    rows = []
    for question, mode, key, word in QUESTIONS:
        result = chat.structural_memory_answer(
            question,
            max_new_tokens=args.max_new_tokens,
        )
        if word is None:
            passed = (
                result.get('memory_known') is False
                and result.get('answer') is None
            )
        else:
            passed = (
                result.get('entity_known') is True
                and result.get('memory_known') is True
                and result.get('predicted_key') == key
                and result.get('memory_mode') == mode
                and result.get('memory_value') == word
                and result.get('answer') == word
            )
        rows.append({
            'question': question,
            'expected_key': key,
            'expected_mode': mode,
            'expected': word,
            'result': result,
            'passed': passed,
        })
    return {
        'state_cursor': chat.state.cursor,
        'pages': len(chat.state.pages),
        'checkpoint_sha256': file_sha(args.child_profile),
        'journal_sha256': file_sha(chat.structural_journal_path),
        'journal_events': chat.structural_journal_events,
        'rows': rows,
        'passed': sum(row['passed'] for row in rows),
        'questions': len(rows),
    }


def run(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous profile evaluation')
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True)
    args.profile = args.output_dir / 'profile.pt'
    child_report = args.output_dir / 'child-report.json'
    written = write_profile(args)
    command = [
        sys.executable,
        '-B',
        str(Path(__file__).resolve()),
        '--checkpoint',
        str(args.checkpoint),
        '--selector',
        str(args.selector),
        '--device',
        args.device,
        '--memory-output-gain',
        str(args.memory_output_gain),
        '--max-new-tokens',
        str(args.max_new_tokens),
        '--child-profile',
        str(args.profile),
        '--child-report',
        str(child_report),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding='utf-8',
    )
    if completed.returncode:
        raise RuntimeError(
            'Fresh-process profile reload failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    child = json.loads(child_report.read_text(encoding='utf-8'))
    passed = (
        child['questions'] == len(QUESTIONS)
        and child['passed'] == child['questions']
        and child['state_cursor'] == written['state_cursor']
        and child['pages'] == written['pages']
        and child['journal_sha256'] == written['journal_sha256']
        and child['journal_events'] == written['journal_events']
    )
    result = {
        'format': 'spora-deepseek-structural-multi-profile-v2',
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'selector': str(args.selector),
        'written': written,
        'child': child,
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Four guarded writes cover three addresses and one correction.',
            'Explicit current/past/later templates are used.',
            'Unknown value and unknown entity cases are retained.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'child_passed': child['passed'],
        'questions': child['questions'],
        'state_cursor': child['state_cursor'],
        'pages': child['pages'],
    }, ensure_ascii=False))
    if not passed:
        raise ValueError('Structural multi-profile verification failed')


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
        '--output-dir',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-multi-profile-v2'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--child-profile', type=Path)
    parser.add_argument('--child-report', type=Path)
    args = parser.parse_args()
    if args.child_profile is not None or args.child_report is not None:
        if args.child_profile is None or args.child_report is None:
            parser.error('Fresh-process mode requires profile and report paths')
        child = read_profile(args)
        args.child_report.parent.mkdir(parents=True, exist_ok=True)
        args.child_report.write_text(
            json.dumps(child, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
    else:
        run(args)
