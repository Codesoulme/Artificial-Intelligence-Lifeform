"""Verify multiple relations and revision history for one structured entity."""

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


ENTITY = KEYS[4]
IDENTITY = '小梅'
DRINK = 'drink_preference'
RESIDENCE = 'residence'
COFFEE = '喜欢喝咖啡'
TEA = '喜欢喝茶'
HANGZHOU = '住在杭州'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def recall(chat):
    drink = chat.structured_memory_answer('小梅喜欢喝什么？')
    residence = chat.structured_memory_answer('小梅住在哪里？')
    return {
        'drink': drink,
        'residence': residence,
        'drink_correct': (
            drink is not None
            and drink.get('answer') == TEA
            and drink.get('relation_label') == DRINK
            and drink.get('key') == ENTITY
        ),
        'residence_correct': (
            residence is not None
            and residence.get('answer') == HANGZHOU
            and residence.get('relation_label') == RESIDENCE
            and residence.get('key') == ENTITY
        ),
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
    first_drink = chat.observe_structured_relation(
        ENTITY,
        DRINK,
        IDENTITY,
        COFFEE,
        query_text='小梅喜欢喝什么？',
    )
    residence = chat.observe_structured_relation(
        ENTITY,
        RESIDENCE,
        IDENTITY,
        HANGZHOU,
        query_text='小梅住在哪里？',
    )
    correction = chat.observe_structured_relation(
        ENTITY,
        DRINK,
        IDENTITY,
        TEA,
        query_text='小梅喜欢喝什么？',
        replace_existing=True,
        retain_previous=True,
    )
    current_drink = chat.read_structured_relation(
        ENTITY,
        DRINK,
    )
    old_drink = chat.read_structured_relation(
        ENTITY,
        DRINK,
        as_of_revision=first_drink.get('revision'),
    )
    result = {
        'writes': {
            'first_drink': first_drink,
            'residence': residence,
            'correction': correction,
        },
        'current_drink': current_drink,
        'old_drink': old_drink,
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
        'current_drink': chat.read_structured_relation(
            ENTITY,
            DRINK,
        ),
        'old_drink': chat.read_structured_relation(
            ENTITY,
            DRINK,
            as_of_revision=1,
        ),
        'residence': chat.read_structured_relation(
            ENTITY,
            RESIDENCE,
        ),
        'recall': recall(chat),
        'status': structural_profile_status(chat),
    }


def run(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous relational memory result')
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
            'Relational memory reload failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    child = json.loads(child_report.read_text(encoding='utf-8'))
    passed = (
        written['writes']['first_drink']['action']
        == 'structured_text_written'
        and written['writes']['residence']['action']
        == 'structured_text_written'
        and written['writes']['correction']['action']
        == 'structured_text_written'
        and written['current_drink']['fact_text'] == TEA
        and written['old_drink']['fact_text'] == COFFEE
        and written['recall']['drink_correct']
        and written['recall']['residence_correct']
        and child['current_drink']['fact_text'] == TEA
        and child['old_drink']['fact_text'] == COFFEE
        and child['residence']['fact_text'] == HANGZHOU
        and child['recall']['drink_correct']
        and child['recall']['residence_correct']
        and child['status']['journal_events'] == 3
    )
    result = {
        'format': 'spora-deepseek-structural-relational-memory-v1',
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'written': written,
        'child': child,
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'One entity with two relations is covered.',
            'One retained prior drink revision is read explicitly.',
            'Relation labels are finite authored identifiers.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'current_drink': child['current_drink']['fact_text'],
        'old_drink': child['old_drink']['fact_text'],
        'residence': child['residence']['fact_text'],
        'journal_events': child['status']['journal_events'],
    }, ensure_ascii=False))
    if not passed:
        raise ValueError('Relational memory verification failed')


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
            / 'runs/research/deepseek-spora-structural-relational-memory-v2'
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
