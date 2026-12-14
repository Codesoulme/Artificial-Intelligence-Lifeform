"""Compare raw DeepSeek and its SPORA-integrated structural path without memory."""

import argparse
import gc
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts.deepseek_spora_runtime_chat import (
    load_raw_free_chat,
    load_structural_free_chat,
)


QUESTIONS = (
    '你现在感到平静还是混乱？',
    '你怎么看待一个人改变自己的想法？',
    '三个苹果吃掉一个还剩几个？',
    '说一句关于秋天的短句。',
)


def run_answers(chat, questions, max_new_tokens):
    rows = []
    for question in questions:
        chat.free_history = []
        result = chat.free_answer(
            question,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.1,
            provenance_mode='formation',
            record_experience=False,
        )
        rows.append({
            'question': question,
            'answer': result['answer'],
            'provenance_route': result['provenance_route'],
            'value_reflection_used': result['value_reflection_used'],
        })
    return rows


def release(chat):
    del chat
    gc.collect()
    torch.cuda.empty_cache()


def run(args):
    torch.manual_seed(args.seed)
    raw = load_raw_free_chat(device=args.device)
    raw_rows = run_answers(raw, QUESTIONS, args.max_new_tokens)
    release(raw)

    torch.manual_seed(args.seed)
    integrated = load_structural_free_chat(
        checkpoint=args.checkpoint,
        device=args.device,
    )
    structural = {
        'layer_indices': list(integrated.decoder.layer_indices),
        'reader_type': type(integrated.decoder.reader).__name__,
        'memory_width': integrated.decoder.reader.memory_width,
        'reader_strength': integrated.decoder.reader.strength,
        'output_adapter': (
            None
            if integrated.decoder.output_adapter is None
            else integrated.decoder.output_adapter.config_dict()
        ),
        'organism_key_count': integrated.organism.config.key_count,
        'organism_memory_width': integrated.organism.config.memory_width,
        'state_current_shape': list(integrated.state.current[0].shape),
        'state_pages': len(integrated.state.pages),
    }
    integrated_rows = run_answers(
        integrated,
        QUESTIONS,
        args.max_new_tokens,
    )
    comparisons = []
    for raw_row, integrated_row in zip(
        raw_rows,
        integrated_rows,
        strict=True,
    ):
        comparisons.append({
            'question': raw_row['question'],
            'raw_answer': raw_row['answer'],
            'integrated_answer': integrated_row['answer'],
            'exact_equal': raw_row['answer'] == integrated_row['answer'],
        })
    result = {
        'format': 'spora-deepseek-structural-parity-v1',
        'checkpoint': str(args.checkpoint),
        'device': args.device,
        'max_new_tokens': args.max_new_tokens,
        'seed': args.seed,
        'structural': structural,
        'comparisons': comparisons,
        'exact_equal': sum(row['exact_equal'] for row in comparisons),
        'questions': len(comparisons),
        'limitations': [
            'Memory is inactive in this parity test.',
            'Text equality does not prove logit equality.',
            'This does not yet prove that stored SPORA memory improves chat.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'exact_equal': result['exact_equal'],
        'questions': result['questions'],
        'structural': structural,
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-parity-v1.json'
        ),
    )
    parser.add_argument(
        '--checkpoint',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-functional-v1/integrated.pt'
        ),
    )
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--seed', type=int, default=71401)
    args = parser.parse_args()
    if not 8 <= args.max_new_tokens <= 512 or args.seed < 0:
        parser.error('Parity settings are invalid')
    run(args)
