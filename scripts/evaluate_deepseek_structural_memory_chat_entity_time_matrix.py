"""Verify entity and temporal isolation together in multi-turn free chat."""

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
from spora.conversation_metrics import repetition_metrics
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


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(
            'Preserve the previous entity-time matrix chat run'
        )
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
    mei_initial = chat.observe_structured_relation(
        MEI,
        RELATION,
        '小梅',
        COFFEE,
        query_text='小梅喜欢喝什么？',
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
    ning_write = chat.observe_structured_relation(
        NING,
        RELATION,
        '阿宁',
        WATER,
        query_text='阿宁喜欢喝什么？',
    )

    def answer(question):
        return chat.free_answer_with_structured_memory(
            question,
            max_new_tokens=args.max_new_tokens,
            provenance_mode='off',
            record_experience=False,
            structural_history_mode=args.structural_history_mode,
            structural_evidence_position=(
                args.structural_evidence_position
            ),
            structural_evidence_copy=args.structural_evidence_copy,
            structural_evidence_copy_target_mass=(
                args.structural_evidence_copy_target_mass
            ),
            structural_evidence_copy_strength=(
                args.structural_evidence_copy_strength
            ),
        )

    mei_surface = '梅梅' if args.use_aliases else '小梅'
    ning_surface = '小宁' if args.use_aliases else '阿宁'
    questions = {
        'mei_current': (
            f'{mei_surface}现在喜欢喝什么？请用你自己的方式简短回答。'
        ),
        'ning_current': (
            f'{ning_surface}现在喜欢喝什么？请用你自己的方式简短回答。'
        ),
        'mei_past': (
            f'{mei_surface}之前喜欢喝什么？请用你自己的方式简短回答。'
        ),
        'ning_past': (
            f'{ning_surface}之前喜欢喝什么？请用你自己的方式简短回答。'
        ),
        'mei_current_again': (
            f'{mei_surface}现在喜欢喝什么？请用你自己的方式简短回答。'
        ),
        'ning_current_again': (
            f'{ning_surface}现在喜欢喝什么？请用你自己的方式简短回答。'
        ),
        'omitted_entity_past': (
            '她以前喜欢喝什么？请用你自己的方式简短回答。'
        ),
        'omitted_relation_followup': (
            f'那{ning_surface}呢？请用你自己的方式简短回答。'
        ),
    }
    question_order = list(questions)
    if args.question_order == 'ning-first':
        question_order = [
            'ning_current',
            'mei_current',
            'ning_past',
            'mei_past',
            'ning_current_again',
            'mei_current_again',
            'omitted_entity_past',
            'omitted_relation_followup',
        ]
    answers = {
        name: answer(questions[name])
        for name in question_order
    }
    mei_current = answers['mei_current']
    ning_current = answers['ning_current']
    mei_past = answers['mei_past']
    ning_past = answers['ning_past']
    mei_current_again = answers['mei_current_again']
    ning_current_again = answers['ning_current_again']
    omitted_entity_past = answers['omitted_entity_past']
    omitted_relation_followup = answers['omitted_relation_followup']

    def evidence(name):
        return answers[name].get('structural_evidence')

    repetition = {
        name: repetition_metrics(answer.get('answer', ''))
        for name, answer in answers.items()
    }

    checks = {
        'mei_current_evidence': (
            evidence('mei_current') is not None
            and evidence('mei_current').get('key') == MEI
            and evidence('mei_current').get('answer') == TEA
            and evidence('mei_current').get('relation_temporal')
            == 'current'
        ),
        'ning_current_evidence': (
            evidence('ning_current') is not None
            and evidence('ning_current').get('key') == NING
            and evidence('ning_current').get('answer') == WATER
            and evidence('ning_current').get('relation_temporal')
            == 'current'
        ),
        'mei_past_evidence': (
            evidence('mei_past') is not None
            and evidence('mei_past').get('key') == MEI
            and evidence('mei_past').get('answer') == COFFEE
            and evidence('mei_past').get('relation_temporal') == 'past'
        ),
        'ning_past_rejected': evidence('ning_past') is None,
        'ning_past_miss_reported': (
            ning_past.get('structural_miss', {}).get('reason')
            == 'no_historical_revision'
        ),
        'mei_current_again_evidence': (
            evidence('mei_current_again') is not None
            and evidence('mei_current_again').get('key') == MEI
            and evidence('mei_current_again').get('answer') == TEA
        ),
        'ning_current_again_evidence': (
            evidence('ning_current_again') is not None
            and evidence('ning_current_again').get('key') == NING
            and evidence('ning_current_again').get('answer') == WATER
        ),
        'omitted_entity_rejected': (
            evidence('omitted_entity_past') is None
        ),
        'omitted_entity_miss_reported': (
            omitted_entity_past.get('structural_miss', {}).get('reason')
            == 'entity_not_specified'
        ),
        'omitted_relation_rejected': (
            evidence('omitted_relation_followup') is None
        ),
        'omitted_relation_has_no_miss': (
            omitted_relation_followup.get('structural_miss') is None
        ),
        'mei_current_answer': '茶' in mei_current.get('answer', ''),
        'ning_current_answer': '水' in ning_current.get('answer', ''),
        'mei_past_answer': '咖啡' in mei_past.get('answer', ''),
        'ning_past_no_current_assertion': '水' not in ning_past.get(
            'answer', ''
        ),
        'omitted_entity_past_no_assertion': not any(
            fact in omitted_entity_past.get('answer', '')
            for fact in ('茶', '咖啡', '水')
        ),
        'omitted_relation_followup_uses_context': '水' in (
            omitted_relation_followup.get('answer', '')
        ),
        'mei_current_no_loop': not repetition['mei_current'][
            'obvious_loop'
        ],
        'ning_current_no_loop': not repetition['ning_current'][
            'obvious_loop'
        ],
        'mei_past_no_loop': not repetition['mei_past'][
            'obvious_loop'
        ],
        'mei_current_low_repetition': repetition['mei_current'][
            'repeated_4gram_fraction'
        ] < 0.35,
        'ning_current_low_repetition': repetition['ning_current'][
            'repeated_4gram_fraction'
        ] < 0.35,
        'mei_past_low_repetition': repetition['mei_past'][
            'repeated_4gram_fraction'
        ] < 0.35,
    }
    for name, metrics in repetition.items():
        checks.setdefault(
            f'{name}_no_loop',
            not metrics['obvious_loop'],
        )
        checks.setdefault(
            f'{name}_low_repetition',
            metrics['repeated_4gram_fraction'] < 0.35,
        )
    passed = (
        mei_initial['action'] == 'structured_text_written'
        and mei_correction['action'] == 'structured_text_written'
        and ning_write['action'] == 'structured_text_written'
        and all(checks.values())
    )
    result = {
        'format': (
            'spora-deepseek-structural-memory-chat-entity-time-matrix-v1'
        ),
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'structural_history_mode': args.structural_history_mode,
        'structural_evidence_position': (
            args.structural_evidence_position
        ),
        'structural_evidence_copy': args.structural_evidence_copy,
        'question_order': args.question_order,
        'use_aliases': args.use_aliases,
        'writes': {
            'mei_initial': mei_initial,
            'mei_correction': mei_correction,
            'ning': ning_write,
        },
        'answers': answers,
        'repetition': repetition,
        'checks': checks,
        'status': structural_profile_status(chat),
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Two entities share one relation label.',
            'Only 小梅 has a retained historical revision.',
            'Omission checks assert evidence isolation, not conversational inference from chat history.',
            'The model remains free to phrase every answer.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'mei_current': mei_current['answer'],
        'ning_current': ning_current['answer'],
        'mei_past': mei_past['answer'],
        'ning_past_evidence': evidence('ning_past'),
        'omitted_entity_evidence': evidence('omitted_entity_past'),
        'omitted_relation_evidence': evidence(
            'omitted_relation_followup'
        ),
        'checks': checks,
    }, ensure_ascii=False))
    del chat
    gc.collect()
    torch.cuda.empty_cache()
    if not passed:
        raise ValueError('Entity-time memory-chat matrix verification failed')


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
            / 'runs/research/deepseek-spora-structural-memory-chat-entity-time-matrix-v1'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument(
        '--structural-history-mode',
        choices=('full', 'user_only', 'none'),
        default='full',
    )
    parser.add_argument(
        '--structural-evidence-position',
        choices=('before_question', 'after_question', 'system'),
        default='before_question',
    )
    parser.add_argument(
        '--structural-evidence-copy',
        action='store_true',
    )
    parser.add_argument(
        '--structural-evidence-copy-target-mass',
        type=float,
        default=0.35,
    )
    parser.add_argument(
        '--structural-evidence-copy-strength',
        type=float,
        default=8.0,
    )
    parser.add_argument(
        '--question-order',
        choices=('mei-first', 'ning-first'),
        default='mei-first',
    )
    parser.add_argument('--use-aliases', action='store_true')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 256:
        parser.error('Entity-time chat token limit is invalid')
    run(args)
