"""Verify structured memory evidence across correction and unrelated turns."""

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


KEY = KEYS[4]
IDENTITY = '小梅'
FIRST_FACT = '喜欢喝咖啡'
FINAL_FACT = '喜欢喝茶'
QUESTION = '小梅喜欢喝什么？请用你自己的方式简短回答。'
UNRELATED = '小梅喜欢什么颜色？请简短回答。'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous multi-turn memory-chat run')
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
    first_write = chat.observe_structured_text(
        KEY,
        IDENTITY,
        FIRST_FACT,
        query_text='小梅喜欢喝什么？',
    )
    first_answer = chat.free_answer_with_structured_memory(
        QUESTION,
        max_new_tokens=args.max_new_tokens,
        provenance_mode='off',
        record_experience=False,
    )
    unrelated_answer = chat.free_answer_with_structured_memory(
        UNRELATED,
        max_new_tokens=args.max_new_tokens,
        provenance_mode='off',
        record_experience=False,
    )
    correction = chat.observe_structured_text(
        KEY,
        IDENTITY,
        FINAL_FACT,
        query_text='小梅喜欢喝什么？',
        replace_existing=True,
    )
    corrected_answer = chat.free_answer_with_structured_memory(
        QUESTION,
        max_new_tokens=args.max_new_tokens,
        provenance_mode='off',
        record_experience=False,
    )
    first_evidence = first_answer.get('structural_evidence')
    unrelated_evidence = unrelated_answer.get('structural_evidence')
    corrected_evidence = corrected_answer.get('structural_evidence')
    passed = (
        first_write['action'] == 'structured_text_written'
        and correction['action'] == 'structured_text_written'
        and first_evidence is not None
        and first_evidence.get('answer') == FIRST_FACT
        and unrelated_evidence is None
        and corrected_evidence is not None
        and corrected_evidence.get('answer') == FINAL_FACT
        and '茶' in corrected_answer.get('answer', '')
    )
    result = {
        'format': 'spora-deepseek-structural-memory-chat-multiturn-v1',
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'first_write': first_write,
        'first_answer': first_answer,
        'unrelated_answer': unrelated_answer,
        'correction': correction,
        'corrected_answer': corrected_answer,
        'status': structural_profile_status(chat),
        'checks': {
            'first_evidence': first_evidence,
            'unrelated_evidence': unrelated_evidence,
            'corrected_evidence': corrected_evidence,
            'corrected_answer_mentions_tea': '茶' in corrected_answer.get('answer', ''),
        },
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Evidence injection is tested across two structured revisions.',
            'The model remains free to phrase the answer.',
            'Unrelated-turn rejection is measured by evidence injection metadata.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'first_answer': first_answer['answer'],
        'unrelated_evidence': unrelated_evidence,
        'corrected_answer': corrected_answer['answer'],
        'corrected_evidence': corrected_evidence,
    }, ensure_ascii=False))
    del chat
    gc.collect()
    torch.cuda.empty_cache()
    if not passed:
        raise ValueError('Multi-turn structured memory chat verification failed')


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
            / 'runs/research/deepseek-spora-structural-memory-chat-multiturn-v1'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 256:
        parser.error('Multi-turn memory-chat token limit is invalid')
    run(args)
