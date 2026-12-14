"""Compare one DeepSeek response with and without structured self-experience."""

import argparse
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts.deepseek_spora_runtime_chat import load_raw_free_chat
from spora.conversation_metrics import repetition_metrics
from spora.dialogue_style import assistant_boilerplate
from spora.value_experience import ValueExperienceStore


QUESTIONS = (
    '你现在感到平静还是混乱？',
    '你此刻更愿意独处还是交流？',
    '你会因为什么改变立场？',
    '什么会让你愿意继续尝试？',
)


def summarize(rows):
    return {
        'questions': len(rows),
        'changed_answers': sum(
            row['with_experience']['answer'] != row['without_experience']['answer']
            for row in rows
        ),
        'with_experience_boilerplate': sum(
            row['with_experience']['assistant_boilerplate']
            for row in rows
        ),
        'without_experience_boilerplate': sum(
            row['without_experience']['assistant_boilerplate']
            for row in rows
        ),
        'with_experience_loops': sum(
            row['with_experience']['obvious_loop']
            for row in rows
        ),
        'without_experience_loops': sum(
            row['without_experience']['obvious_loop']
            for row in rows
        ),
        'with_experience_character_median': statistics.median(
            row['with_experience']['characters']
            for row in rows
        ),
        'without_experience_character_median': statistics.median(
            row['without_experience']['characters']
            for row in rows
        ),
    }


def answer(chat, question, max_new_tokens):
    chat.free_history = []
    result = chat.free_answer(
        question,
        max_new_tokens=max_new_tokens,
        repetition_penalty=1.1,
        provenance_mode='formation',
        record_experience=False,
    )
    text = result['answer']
    return {
        'answer': text,
        'characters': len(''.join(text.split())),
        'value_reflection_used': result['value_reflection_used'],
        'value_reflection_packet': result[
            'value_reflection_packet'
        ],
        'value_reflection_experience_ids': result[
            'value_reflection_experience_ids'
        ],
        **repetition_metrics(text),
        **assistant_boilerplate(text),
    }


def run(args):
    store = ValueExperienceStore(args.journal)
    chat = load_raw_free_chat(
        value_store=store,
        device=args.device,
        torch_dtype=args.torch_dtype,
        free_adapter_path=args.free_adapter,
    )
    chat.reflection_evidence_policy = (
        'review'
        if args.allow_review_memory
        else 'feedback_only'
    )
    questions = list(QUESTIONS)
    if args.limit:
        questions = questions[:args.limit]
    rows = []
    torch.manual_seed(args.seed)
    for question in questions:
        chat.value_store = store
        with_experience = answer(
            chat,
            question,
            args.max_new_tokens,
        )
        chat.value_store = None
        without_experience = answer(
            chat,
            question,
            args.max_new_tokens,
        )
        rows.append({
            'question': question,
            'with_experience': with_experience,
            'without_experience': without_experience,
        })
        print(json.dumps({
            'question': question,
            'experience_ids': with_experience[
                'value_reflection_experience_ids'
            ],
            'changed': (
                with_experience['answer']
                != without_experience['answer']
            ),
        }, ensure_ascii=False), flush=True)
    result = {
        'format': 'spora-self-experience-reflection-smoke-v1',
        'journal': str(args.journal),
        'free_adapter': (
            None
            if args.free_adapter is None
            else str(args.free_adapter)
        ),
        'reflection_evidence_policy': chat.reflection_evidence_policy,
        'device': args.device,
        'torch_dtype': args.torch_dtype,
        'max_new_tokens': args.max_new_tokens,
        'seed': args.seed,
        'summary': summarize(rows),
        'rows': rows,
        'limitations': [
            'Exact review questions test recall and conditioning, not paraphrase generalization.',
            'A changed answer is not automatically a better answer.',
            'No response is rewritten or forced to copy the selected experience.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(result['summary'], ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--journal',
        type=Path,
        default=(
            ROOT
            / 'data/spora-self-state-relevant-memory-reviewed-v2-20261213.jsonl'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-self-experience-reflection-smoke-v1.json'
        ),
    )
    parser.add_argument('--max-new-tokens', type=int, default=96)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--free-adapter', type=Path)
    parser.add_argument('--allow-review-memory', action='store_true')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument(
        '--torch-dtype',
        choices=('float16', 'float32'),
        default='float16',
    )
    parser.add_argument('--seed', type=int, default=71394)
    args = parser.parse_args()
    if (
        not 16 <= args.max_new_tokens <= 512
        or args.limit < 0
        or args.seed < 0
    ):
        parser.error('Reflection smoke settings are invalid')
    run(args)
