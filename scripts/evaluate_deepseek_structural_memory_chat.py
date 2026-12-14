"""Verify free chat can use structured memory as evidence."""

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
FACT = '喜欢喝咖啡'
QUESTION = '小梅喜欢喝什么？请用你自己的方式简短回答。'
UNRELATED = '小梅今天心情如何？请简短回答。'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run(args):
    if args.output_dir.exists():
        raise FileExistsError('Preserve the previous memory-chat result')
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
    write = chat.observe_structured_text(
        KEY,
        IDENTITY,
        FACT,
        query_text='小梅喜欢喝什么？',
    )
    answer = chat.free_answer_with_structured_memory(
        QUESTION,
        max_new_tokens=args.max_new_tokens,
        provenance_mode='off',
        record_experience=False,
    )
    unrelated = chat.free_answer_with_structured_memory(
        UNRELATED,
        max_new_tokens=args.max_new_tokens,
        provenance_mode='off',
        record_experience=False,
    )
    passed = (
        write['action'] == 'structured_text_written'
        and answer['structural_evidence']['answer'] == FACT
        and '咖啡' in answer['answer']
        and unrelated['structural_evidence'] is None
    )
    result = {
        'format': 'spora-deepseek-structural-memory-chat-v1',
        'source_checkpoint': str(args.checkpoint),
        'source_checkpoint_sha256': file_sha(args.checkpoint),
        'profile': str(args.profile),
        'write': write,
        'answer': answer,
        'unrelated': unrelated,
        'status': structural_profile_status(chat),
        'passed': passed,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Memory evidence is injected as fact context, not an answer constraint.',
            'One deterministic free generation is measured.',
            'The structured fact must still pass deterministic recall.',
        ],
    }
    (args.output_dir / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'passed': passed,
        'answer': answer['answer'],
        'evidence': answer['structural_evidence'],
        'unrelated_evidence': unrelated['structural_evidence'],
    }, ensure_ascii=False))
    del chat
    gc.collect()
    torch.cuda.empty_cache()
    if not passed:
        raise ValueError('Structured memory chat verification failed')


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
            / 'runs/research/deepseek-spora-structural-memory-chat-v2'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 256:
        parser.error('Memory-chat token limit is invalid')
    run(args)
