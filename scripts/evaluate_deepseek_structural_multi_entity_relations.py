"""Verify shared relation labels remain isolated across multiple entities."""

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


RELATION = 'drink_preference'
MEI = KEYS[4]
NING = KEYS[1]
COFFEE = '喜欢喝咖啡'
TEA = '喜欢喝茶'
WATER = '喜欢喝水'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def recall(chat):
    mei = chat.structured_memory_answer('小梅喜欢喝什么？')
    mei_alias = chat.structured_memory_answer('梅梅喜欢喝什么？')
    ning = chat.structured_memory_answer('阿宁喜欢喝什么？')
    ning_alias = chat.structured_memory_answer('小宁喜欢喝什么？')
    unknown = chat.structured_memory_answer('阿松喜欢喝什么？')
    cross = chat.structured_memory_answer('小梅住在哪里？')
    rows = {
        'mei': mei,
        'mei_alias': mei_alias,
        'ning': ning,
        'ning_alias': ning_alias,
        'unknown': unknown,
        'cross_relation': cross,
    }
    return {
        **rows,
        'mei_correct': (
            mei is not None
            and mei.get('answer') == TEA
            and mei.get('key') == MEI
            and mei.get('relation_label') == RELATION
        ),
        'mei_alias_correct': (
            mei_alias is not None
            and mei_alias.get('answer') == TEA
            and mei_alias.get('key') == MEI
        ),
        'ning_correct': (
            ning is not None
            and ning.get('answer') == WATER
            and ning.get('key') == NING
            and ning.get('relation_label') == RELATION
        ),
        'ning_alias_correct': (
            ning_alias is not None
            and ning_alias.get('answer') == WATER
            and ning_alias.get('key') == NING
        ),
        'unknown_rejected': unknown is None,
        'cross_relation_rejected': cross is None,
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
    mei_first = chat.observe_structured_relation(
        MEI,
        RELATION,
        '小梅',
        COFFEE,
        query_text='小梅喜欢喝什么？',
    )
    ning = chat.observe_structured_relation(
        NING,
        RELATION,
        '阿宁',
        WATER,
        query_text='阿宁喜欢喝什么？',
    )
    mei_correction = chat.observe_structured_relation(
        MEI,
        RELATION,
        '小梅',
        TEA,
        query_text='小梅喜欢喝什么？',
        replace_existing=True,
        retain_previous=True,
    )
    result = {
        'writes': {
            'mei_first': mei_first,
            'ning': ning,
            'mei_correction': mei_correction,
        },
        'mei_old': chat.read_structured_relation(
            MEI,
            RELATION,
            as_of_revision=1,
        ),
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
        'mei': chat.read_structured_relation(MEI, RELATION),
        'ning': chat.read_structured_relation(NING, RELATION),
        'mei_old': chat.read_structured_relation(
            MEI,
            RELATION,
            as_of_revision=1,
        ),
        'recall': recall(chat),
        'status': structural_profile_status(chat),
    }


def run(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous multi-entity relation run')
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
            'Multi-entity relation reload failed\n'
            f'stdout:\n{completed.stdout}\n'
            f'stderr:\n{completed.stderr}'
        )
    child = json.loads(child_report.read_text(encoding='utf-8'))
    flags = (
        written['recall']['mei_correct'],
        written['recall']['mei_alias_correct'],
        written['recall']['ning_correct'],
        written['recall']['ning_alias_correct'],
        written['recall']['unknown_rejected'],
        written['recall']['cross_relation_rejected'],
        child['recall']['mei_correct'],
        child['recall']['mei_alias_correct'],
        child['recall']['ning_correct'],
        child['recall']['ning_alias_correct'],
        child['recall']['unknown_rejected'],
        child['recall']['cross_relation_rejected'],
    )
    passed = (
        all(flags)
        and written['mei_old']['fact_text'] == COFFEE
        and child['mei']['fact_text'] == TEA
        and child['ning']['fact_text'] == WATER
        and child['mei_old']['fact_text'] == COFFEE
        and child['status']['journal_events'] == 3
    )
    result = {
        'format': 'spora-deepseek-structural-multi-entity-relations-v1',
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'written': written,
        'child': child,
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Two entities share one finite relation label.',
            'One corrected entity retains one old relation revision.',
            'Unknown identity and missing relation cases are included.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'mei': child['mei']['fact_text'],
        'ning': child['ning']['fact_text'],
        'mei_old': child['mei_old']['fact_text'],
        'journal_events': child['status']['journal_events'],
    }, ensure_ascii=False))
    if not passed:
        raise ValueError('Multi-entity relation verification failed')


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
            / 'runs/research/deepseek-spora-structural-multi-entity-relations-v1'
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
