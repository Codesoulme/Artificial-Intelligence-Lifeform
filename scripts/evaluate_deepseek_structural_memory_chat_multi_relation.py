"""Verify same-entity multi-relation evidence in multi-turn free chat."""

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


ENTITY = KEYS[4]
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


def run(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous multi-relation chat run')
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
    coffee_write = chat.observe_structured_relation(
        ENTITY,
        DRINK,
        '小梅',
        COFFEE,
        query_text='小梅喜欢喝什么？',
    )
    residence_write = chat.observe_structured_relation(
        ENTITY,
        RESIDENCE,
        '小梅',
        HANGZHOU,
        query_text='小梅住在哪里？',
    )
    correction = chat.observe_structured_relation(
        ENTITY,
        DRINK,
        '小梅',
        TEA,
        query_text='小梅喜欢喝什么？',
        replace_existing=True,
        retain_previous=True,
    )

    def answer(question):
        return chat.free_answer_with_structured_memory(
            question,
            max_new_tokens=args.max_new_tokens,
            provenance_mode='off',
            record_experience=False,
        )

    current_drink = answer(
        '小梅喜欢喝什么？请用你自己的方式简短回答。'
    )
    residence = answer(
        '小梅住在哪里？请用你自己的方式简短回答。'
    )
    past_drink = answer(
        '小梅之前喜欢喝什么？请用你自己的方式简短回答。'
    )
    current_again = answer(
        '小梅现在喜欢喝什么？请用你自己的方式简短回答。'
    )
    past_residence = answer(
        '小梅之前住在哪里？请用你自己的方式简短回答。'
    )
    checks = {
        'current_drink_evidence': (
            current_drink.get('structural_evidence', {}).get('answer')
            == TEA
            and current_drink['structural_evidence'].get(
                'relation_temporal'
            ) == 'current'
        ),
        'residence_evidence': (
            residence.get('structural_evidence', {}).get('answer')
            == HANGZHOU
            and residence['structural_evidence'].get('relation_label')
            == RESIDENCE
        ),
        'past_drink_evidence': (
            past_drink.get('structural_evidence', {}).get('answer')
            == COFFEE
            and past_drink['structural_evidence'].get(
                'relation_temporal'
            ) == 'past'
        ),
        'current_again_evidence': (
            current_again.get('structural_evidence', {}).get('answer')
            == TEA
        ),
        'past_residence_rejected': (
            past_residence.get('structural_evidence') is None
        ),
        'current_answer': '茶' in current_drink.get('answer', ''),
        'residence_answer': '杭州' in residence.get('answer', ''),
        'past_answer': '咖啡' in past_drink.get('answer', ''),
    }
    passed = (
        coffee_write['action'] == 'structured_text_written'
        and residence_write['action'] == 'structured_text_written'
        and correction['action'] == 'structured_text_written'
        and all(checks.values())
    )
    result = {
        'format': 'spora-deepseek-structural-memory-chat-multi-relation-v1',
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'writes': {
            'coffee': coffee_write,
            'residence': residence_write,
            'correction': correction,
        },
        'answers': {
            'current_drink': current_drink,
            'residence': residence,
            'past_drink': past_drink,
            'current_again': current_again,
            'past_residence': past_residence,
        },
        'checks': checks,
        'status': structural_profile_status(chat),
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'One entity has two explicit relation labels.',
            'Only the corrected relation has a retained historical revision.',
            'The model remains free to phrase every answer.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'current_drink': current_drink['answer'],
        'residence': residence['answer'],
        'past_drink': past_drink['answer'],
        'past_residence_evidence': past_residence.get(
            'structural_evidence'
        ),
        'checks': checks,
    }, ensure_ascii=False))
    del chat
    gc.collect()
    torch.cuda.empty_cache()
    if not passed:
        raise ValueError('Multi-relation memory-chat verification failed')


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
            / 'runs/research/deepseek-spora-structural-memory-chat-multi-relation-v1'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 256:
        parser.error('Multi-relation chat token limit is invalid')
    run(args)
