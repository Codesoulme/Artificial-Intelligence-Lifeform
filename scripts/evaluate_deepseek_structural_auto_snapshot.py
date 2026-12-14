"""Verify threshold-triggered snapshots and generation retention cleanup."""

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
    structural_profile_status,
)
from spora.structural_entities import KEYS, NAMES
from spora.structural_snapshot import load_manifest
from spora.value_vocabulary import VALUE_WORDS


WRITES = (
    (KEYS[0], 1),
    (KEYS[1], 6),
    (KEYS[2], 7),
    (KEYS[3], 3),
    (KEYS[0], 2),
    (KEYS[7], 5),
    (KEYS[4], 0),
)
QUESTIONS = (
    (f'{NAMES[0]}当前的值是多少？', 'current', KEYS[0], VALUE_WORDS[2]),
    (f'{NAMES[0]}之前的值是多少？', 'past', KEYS[0], VALUE_WORDS[1]),
    (f'{NAMES[1]}现在记录的饮品是什么？', 'current', KEYS[1], VALUE_WORDS[6]),
    (f'{NAMES[2]}现在记录的饮品是什么？', 'current', KEYS[2], VALUE_WORDS[7]),
    (f'{NAMES[3]}现在记录的饮品是什么？', 'current', KEYS[3], VALUE_WORDS[3]),
    (f'{NAMES[4]}现在记录的饮品是什么？', 'current', KEYS[4], VALUE_WORDS[0]),
    (f'{NAMES[7]}现在记录的饮品是什么？', 'current', KEYS[7], VALUE_WORDS[5]),
)


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_summary(profile):
    manifest = load_manifest(profile)
    if manifest is None:
        return None
    return {
        **manifest,
        'manifest': str(manifest['manifest']),
        'checkpoint_path': str(manifest['checkpoint_path']),
        'journal_path': str(manifest['journal_path']),
    }


def write_profile(args):
    prepare_structural_profile(args.checkpoint, args.profile)
    chat = load_structural_free_chat(
        checkpoint=args.profile,
        device=args.device,
        journal=True,
        snapshot_every=2,
        snapshot_keep=2,
    )
    attach_structural_selector(
        chat,
        args.selector,
        gain=args.memory_output_gain,
    )
    rows = []
    for key, value in WRITES:
        result = chat.observe_sourced(
            key,
            value,
            'direct',
            1.0,
        )
        rows.append({
            'key': key,
            'value': value,
            'result': result,
            'status': structural_profile_status(chat),
        })
        print(json.dumps({
            'key': key,
            'journal_sequence': result.get('journal_sequence'),
            'snapshot_generation': result.get(
                'automatic_snapshot',
                {},
            ).get('snapshot_generation'),
        }, ensure_ascii=False), flush=True)
    summary = {
        'rows': rows,
        'status': structural_profile_status(chat),
        'manifest': manifest_summary(args.profile),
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
        rows.append({
            'question': question,
            'expected_key': key,
            'expected_mode': mode,
            'expected': word,
            'result': result,
            'passed': (
                result.get('entity_known') is True
                and result.get('memory_known') is True
                and result.get('predicted_key') == key
                and result.get('memory_mode') == mode
                and result.get('memory_value') == word
                and result.get('answer') == word
            ),
        })
    return {
        'status': structural_profile_status(chat),
        'manifest': manifest_summary(args.child_profile),
        'rows': rows,
        'passed': sum(row['passed'] for row in rows),
        'questions': len(rows),
    }


def run(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous automatic snapshot run')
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
            'Automatic snapshot reload failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    child = json.loads(child_report.read_text(encoding='utf-8'))
    generations = [
        row['result'].get('automatic_snapshot', {}).get(
            'snapshot_generation'
        )
        for row in written['rows']
        if 'automatic_snapshot' in row['result']
    ]
    passed = (
        generations == [1, 2, 3]
        and child['passed'] == child['questions']
        and child['manifest']['generation'] == 3
        and child['status']['journal_events'] == 1
    )
    result = {
        'format': 'spora-deepseek-structural-auto-snapshot-v1',
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'automatic_generations': generations,
        'written': written,
        'child': child,
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Three automatic generations are covered.',
            'The final journal contains one post-snapshot event.',
            'Cleanup retains the newest two generations.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'generations': generations,
        'child_passed': child['passed'],
        'questions': child['questions'],
        'post_snapshot_events': child['status']['journal_events'],
    }, ensure_ascii=False))
    if not passed:
        raise ValueError('Automatic snapshot verification failed')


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
            / 'runs/research/deepseek-spora-structural-auto-snapshot-v1'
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
