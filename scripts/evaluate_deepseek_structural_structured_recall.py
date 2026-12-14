"""Verify structured-text natural recall after journal reload."""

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
from spora.structural_entities import KEYS


KEY = KEYS[4]
IDENTITY = '小梅'
FACT = '喜欢喝咖啡'
NATURAL_QUESTION = '小梅喜欢喝什么？'
ALIAS_QUESTION = '梅梅喜欢喝什么？'
UNRELATED_QUESTION = '小梅今天心情如何？'
RELATION_QUESTION = '小梅的朋友喜欢喝什么？'
SYNONYM_QUESTIONS = (
    '小梅平时爱喝什么？',
    '小梅最常喝什么？',
    '小梅喜欢喝哪类饮品？',
)
COLOR_QUESTION = '小梅喜欢什么颜色？'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def recall(chat):
    natural = chat.structural_memory_answer(NATURAL_QUESTION)
    alias = chat.structural_memory_answer(ALIAS_QUESTION)
    synonyms = [
        chat.structural_memory_answer(question)
        for question in SYNONYM_QUESTIONS
    ]
    unrelated = chat.structured_memory_answer(UNRELATED_QUESTION)
    relation = chat.structured_memory_answer(RELATION_QUESTION)
    color = chat.structured_memory_answer(COLOR_QUESTION)
    return {
        'natural': natural,
        'alias': alias,
        'synonyms': synonyms,
        'unrelated': unrelated,
        'relation': relation,
        'color': color,
        'natural_correct': (
            natural.get('kind') == 'structured_memory_answer'
            and natural.get('answer') == FACT
            and natural.get('key') == KEY
        ),
        'alias_correct': (
            alias.get('kind') == 'structured_memory_answer'
            and alias.get('answer') == FACT
            and alias.get('key') == KEY
        ),
        'synonyms_correct': all(
            result.get('kind') == 'structured_memory_answer'
            and result.get('answer') == FACT
            and result.get('key') == KEY
            for result in synonyms
        ),
        'unrelated_rejected': unrelated is None,
        'relation_rejected': relation is None,
        'color_rejected': color is None,
    }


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
    write = chat.observe_structured_text(
        KEY,
        IDENTITY,
        FACT,
        query_text=NATURAL_QUESTION,
    )
    result = {
        'write': write,
        'record': chat.read_structured_text(KEY),
        'recall': recall(chat),
        'status': structural_profile_status(chat),
    }
    del chat
    gc.collect()
    torch.cuda.empty_cache()
    return result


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
    return {
        'record': chat.read_structured_text(KEY),
        'recall': recall(chat),
        'status': structural_profile_status(chat),
    }


def run(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous structured recall result')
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
            'Structured recall reload failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    child = json.loads(child_report.read_text(encoding='utf-8'))
    flags = (
        child['recall']['natural_correct'],
        child['recall']['alias_correct'],
        child['recall']['synonyms_correct'],
        child['recall']['unrelated_rejected'],
        child['recall']['relation_rejected'],
        child['recall']['color_rejected'],
    )
    passed = all(flags) and child['record']['fact_text'] == FACT
    result = {
        'format': 'spora-deepseek-structural-structured-recall-v1',
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'written': written,
        'child': child,
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Recall combines relation terms with deterministic lexical matching.',
            'The fact is returned verbatim rather than generated.',
            'Ambiguous duplicate records are not covered by this run.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'natural_correct': child['recall']['natural_correct'],
        'alias_correct': child['recall']['alias_correct'],
        'synonyms_correct': child['recall']['synonyms_correct'],
        'unrelated_rejected': child['recall']['unrelated_rejected'],
        'relation_rejected': child['recall']['relation_rejected'],
        'color_rejected': child['recall']['color_rejected'],
    }, ensure_ascii=False))
    if not passed:
        raise ValueError('Structured recall verification failed')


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
            / 'runs/research/deepseek-spora-structural-structured-recall-v2'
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
        child = read_profile(args)
        args.child_report.write_text(
            json.dumps(child, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
    else:
        run(args)
