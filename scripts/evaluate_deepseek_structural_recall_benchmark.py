"""Evaluate structured recall over held-out relation paraphrases."""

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


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_dataset(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if payload.get('format') != 'spora-structured-recall-paraphrase-v1':
        raise ValueError('Unsupported recall benchmark format')
    records = payload.get('records')
    cases = payload.get('cases')
    if not isinstance(records, list) or not records:
        raise ValueError('Recall benchmark records are missing')
    if not isinstance(cases, list) or not cases:
        raise ValueError('Recall benchmark cases are missing')
    keys = [row['key'] for row in records]
    if len(keys) != len(set(keys)):
        raise ValueError('Recall benchmark keys are duplicated')
    return payload


def write_records(args, dataset):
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
    for row in dataset['records']:
        result = chat.observe_structured_text(
            row['key'],
            row['identity'],
            row['fact'],
        )
        if result['action'] != 'structured_text_written':
            raise ValueError(
                f"Structured benchmark write was rejected: {row}"
            )
        writes.append({
            'key': row['key'],
            'identity': row['identity'],
            'fact': row['fact'],
            'relation': row['relation'],
            'result': result,
        })
    summary = {
        'writes': writes,
        'status': structural_profile_status(chat),
    }
    del chat
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def read_benchmark(args, dataset):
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
    records = {row['key']: row for row in dataset['records']}
    rows = []
    for case in dataset['cases']:
        result = chat.structured_memory_answer(case['question'])
        expected = case['expected_key']
        if expected is None:
            passed = result is None
        else:
            target = records[expected]
            passed = (
                result is not None
                and result.get('kind') == 'structured_memory_answer'
                and result.get('key') == expected
                and result.get('answer') == target['fact']
            )
        rows.append({
            **case,
            'result': result,
            'passed': passed,
        })
    positives = sum(row['expected_key'] is not None for row in rows)
    negatives = len(rows) - positives
    true_positive = sum(
        row['expected_key'] is not None and row['passed']
        for row in rows
    )
    true_negative = sum(
        row['expected_key'] is None and row['passed']
        for row in rows
    )
    return {
        'rows': rows,
        'positives': positives,
        'negatives': negatives,
        'true_positive': true_positive,
        'true_negative': true_negative,
        'false_negative': positives - true_positive,
        'false_positive': negatives - true_negative,
        'passed': sum(row['passed'] for row in rows),
        'questions': len(rows),
        'failures': [row for row in rows if not row['passed']],
        'status': structural_profile_status(chat),
    }


def run(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous recall benchmark')
    dataset = load_dataset(args.dataset)
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True)
    args.profile = args.output_dir / 'profile.pt'
    child_report = args.output_dir / 'child-report.json'
    written = write_records(args, dataset)
    command = [
        sys.executable,
        '-B',
        str(Path(__file__).resolve()),
        '--checkpoint',
        str(args.checkpoint),
        '--selector',
        str(args.selector),
        '--dataset',
        str(args.dataset),
        '--device',
        args.device,
        '--memory-output-gain',
        str(args.memory_output_gain),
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
            'Recall benchmark child failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    child = json.loads(child_report.read_text(encoding='utf-8'))
    passed = (
        child['passed'] == child['questions']
        and child['false_positive'] == 0
        and child['false_negative'] == 0
    )
    result = {
        'format': 'spora-deepseek-structural-recall-benchmark-v1',
        'dataset': str(args.dataset),
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'written': written,
        'child': child,
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'The authored benchmark is small and relation-focused.',
            'Paraphrases use finite relation terms, not open-domain semantics.',
            'A fresh process replays the journal before evaluation.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'questions': child['questions'],
        'true_positive': child['true_positive'],
        'positives': child['positives'],
        'true_negative': child['true_negative'],
        'negatives': child['negatives'],
        'false_positive': child['false_positive'],
        'false_negative': child['false_negative'],
    }, ensure_ascii=False))
    if not passed:
        failures = json.dumps(
            child['failures'],
            ensure_ascii=False,
        )
        raise ValueError(f'Recall benchmark failures: {failures}')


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
        '--dataset',
        type=Path,
        default=(
            ROOT
            / 'data/spora-structured-recall-paraphrase-v1.json'
        ),
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-recall-benchmark-v1'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--child-profile', type=Path)
    parser.add_argument('--child-report', type=Path)
    args = parser.parse_args()
    if args.child_profile is not None or args.child_report is not None:
        if args.child_profile is None or args.child_report is None:
            parser.error('Fresh-process mode requires profile and report paths')
        child = read_benchmark(args, load_dataset(args.dataset))
        args.child_report.write_text(
            json.dumps(child, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
    else:
        run(args)
