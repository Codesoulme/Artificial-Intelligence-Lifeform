"""Verify multi-entity evidence isolation during free chat."""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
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
TEA = '喜欢喝茶'
WATER = '喜欢喝水'
MEI_QUESTION = '小梅喜欢喝什么？请用你自己的方式简短回答。'
NING_QUESTION = '阿宁喜欢喝什么？请用你自己的方式简短回答。'
COLOR_QUESTION = '小梅喜欢什么颜色？请简短回答。'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous multi-entity chat run')
    started = time.perf_counter()
    args.output_dir.mkdir(parents=True)
    args.profile = args.output_dir / 'profile.pt'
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
    mei_write = chat.observe_structured_relation(
        MEI,
        RELATION,
        '小梅',
        TEA,
        query_text='小梅喜欢喝什么？',
    )
    ning_write = chat.observe_structured_relation(
        NING,
        RELATION,
        '阿宁',
        WATER,
        query_text='阿宁喜欢喝什么？',
    )
    mei_answer = chat.free_answer_with_structured_memory(
        MEI_QUESTION,
        max_new_tokens=args.max_new_tokens,
        provenance_mode='off',
        record_experience=False,
    )
    ning_answer = chat.free_answer_with_structured_memory(
        NING_QUESTION,
        max_new_tokens=args.max_new_tokens,
        provenance_mode='off',
        record_experience=False,
    )
    color_answer = chat.free_answer_with_structured_memory(
        COLOR_QUESTION,
        max_new_tokens=args.max_new_tokens,
        provenance_mode='off',
        record_experience=False,
    )
    mei_evidence = mei_answer.get('structural_evidence')
    ning_evidence = ning_answer.get('structural_evidence')
    color_evidence = color_answer.get('structural_evidence')
    checks = {
        'mei_evidence': (
            mei_evidence is not None
            and mei_evidence.get('answer') == TEA
            and mei_evidence.get('key') == MEI
        ),
        'ning_evidence': (
            ning_evidence is not None
            and ning_evidence.get('answer') == WATER
            and ning_evidence.get('key') == NING
        ),
        'mei_answer': '茶' in mei_answer.get('answer', ''),
        'ning_answer': '水' in ning_answer.get('answer', ''),
        'color_no_evidence': color_evidence is None,
    }
    passed = (
        mei_write['action'] == 'structured_text_written'
        and ning_write['action'] == 'structured_text_written'
        and all(checks.values())
    )
    result = {
        'format': 'spora-deepseek-structural-memory-chat-multi-entity-v1',
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'writes': {
            'mei': mei_write,
            'ning': ning_write,
        },
        'answers': {
            'mei': mei_answer,
            'ning': ning_answer,
            'color': color_answer,
        },
        'checks': checks,
        'status': structural_profile_status(chat),
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Two entities share one relation label.',
            'Evidence injection is checked independently for each answer.',
            'The model remains free to phrase both responses.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'mei_answer': mei_answer['answer'],
        'ning_answer': ning_answer['answer'],
        'color_evidence': color_evidence,
        'checks': checks,
    }, ensure_ascii=False))
    del chat
    gc.collect()
    torch.cuda.empty_cache()
    if not passed:
        raise ValueError('Multi-entity memory-chat verification failed')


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
            / 'runs/research/deepseek-spora-structural-memory-chat-multi-entity-v1'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 256:
        parser.error('Multi-entity chat token limit is invalid')
    run(args)
