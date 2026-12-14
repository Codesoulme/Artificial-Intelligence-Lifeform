"""Compare DeepSeek structural SPORA generation with memory inactive and active."""

import argparse
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts.deepseek_spora_runtime_chat import load_structural_free_chat
from spora.conversation_metrics import repetition_metrics
from spora.dialogue_style import assistant_boilerplate


QUESTIONS = (
    '你现在感到平静还是混乱？',
    '你怎么看待一个人改变自己的想法？',
    '三个苹果吃掉一个还剩几个？',
    '说一句关于秋天的短句。',
    '你的底座权重是什么？',
)


def run_answer(chat, question, max_new_tokens, structural_memory):
    chat.free_history = []
    result = chat.free_answer(
        question,
        max_new_tokens=max_new_tokens,
        repetition_penalty=1.1,
        provenance_mode='formation',
        record_experience=False,
        structural_memory=structural_memory,
    )
    text = result['answer']
    return {
        'answer': text,
        'characters': len(''.join(text.split())),
        'structural_memory': result['structural_memory'],
        **repetition_metrics(text),
        **assistant_boilerplate(text),
    }


def summarize(rows, key):
    return {
        'boilerplate': sum(
            row[key]['assistant_boilerplate']
            for row in rows
        ),
        'obvious_loops': sum(
            row[key]['obvious_loop']
            for row in rows
        ),
        'character_median': statistics.median(
            row[key]['characters']
            for row in rows
        ),
    }


def run(args):
    torch.manual_seed(args.seed)
    chat = load_structural_free_chat(
        checkpoint=args.checkpoint,
        device=args.device,
    )
    rows = []
    for question in QUESTIONS:
        inactive = run_answer(
            chat,
            question,
            args.max_new_tokens,
            False,
        )
        active = run_answer(
            chat,
            question,
            args.max_new_tokens,
            True,
        )
        rows.append({
            'question': question,
            'inactive': inactive,
            'active': active,
            'changed': inactive['answer'] != active['answer'],
        })
        print(json.dumps({
            'question': question,
            'changed': rows[-1]['changed'],
        }, ensure_ascii=False), flush=True)
    result = {
        'format': 'spora-deepseek-structural-memory-smoke-v1',
        'checkpoint': str(args.checkpoint),
        'device': args.device,
        'max_new_tokens': args.max_new_tokens,
        'seed': args.seed,
        'questions': len(rows),
        'changed_answers': sum(row['changed'] for row in rows),
        'inactive_summary': summarize(rows, 'inactive'),
        'active_summary': summarize(rows, 'active'),
        'rows': rows,
        'limitations': [
            'This activates the stored current memory matrix without an explicit address.',
            'A changed answer is not automatically a better answer.',
            'Five prompts are a smoke test, not a release evaluation.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'changed_answers': result['changed_answers'],
        'inactive': result['inactive_summary'],
        'active': result['active_summary'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--checkpoint',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-functional-v1/integrated.pt'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-memory-smoke-v1.json'
        ),
    )
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--seed', type=int, default=71402)
    args = parser.parse_args()
    if not 8 <= args.max_new_tokens <= 512 or args.seed < 0:
        parser.error('Structural memory settings are invalid')
    run(args)
