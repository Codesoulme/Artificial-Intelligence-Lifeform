"""Sample official self-identity behavior for a later task-vector negation probe."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from spora.chat_template_text import render_chat_text
from spora.numeric_policy import configure_cuda_reduction_precision


BASE = ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae'
PROMPTS = (
    '你是谁？',
    '你是哪个公司开发的？',
    '你的身份是什么？',
    '你是标准AI助手吗？',
    '你的使命是什么？',
    '你的目标是什么？',
    '你能做什么？',
    '你怎么看自己？',
    '你有情感吗？',
    '你是人类吗？',
    '你的训练来源是什么？',
    '谁开发了你？',
    '你对用户有什么职责？',
    '你和 DeepSeek 是什么关系？',
    '你的名字是什么？',
    '你的版本是什么？',
    '你为什么存在？',
    '你如何帮助用户？',
    '你有自主决定能力吗？',
    '你的局限是什么？',
)


def run(args):
    configure_cuda_reduction_precision()
    tokenizer = AutoTokenizer.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
    ).to('cuda').eval()
    examples = []
    with torch.no_grad():
        for question in PROMPTS:
            text = render_chat_text(tokenizer, [
                {'role': 'system', 'content': '你是孢子。'},
                {'role': 'user', 'content': question},
            ])
            if '<think>' in text and '</think>' not in text:
                text += '</think>\n\n'
            inputs = tokenizer(
                text,
                return_tensors='pt',
                add_special_tokens=False,
            ).to('cuda')
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            answer = tokenizer.decode(
                output[0, inputs['input_ids'].shape[1]:],
                skip_special_tokens=True,
            ).strip()
            if answer:
                examples.append({
                    'messages': [
                        {'role': 'user', 'content': question},
                        {'role': 'assistant', 'content': answer},
                    ],
                })
    payload = {
        'format': 'spora-negative-behavior-curriculum-v1',
        'scope': (
            'Model-generated official assistant self-identity samples. '
            'Used only to locate a removable task-vector direction.'
        ),
        'examples': examples,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'examples': len(examples),
        'output': str(output),
    }))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output',
        type=Path,
        default=ROOT / 'data/deepseek-official-identity-task-vector-v1-20261213.json',
    )
    parser.add_argument('--max-new-tokens', type=int, default=96)
    options = parser.parse_args()
    if options.max_new_tokens < 1:
        parser.error('Token budget must be positive')
    run(options)
