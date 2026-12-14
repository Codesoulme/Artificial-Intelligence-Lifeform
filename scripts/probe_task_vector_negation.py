"""Apply a negative low-rank task vector to selected linear projections."""

import argparse
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from spora.chat_template_text import render_chat_text
from spora.dialogue_style import assistant_boilerplate
from spora.free_adapter import resolve_module
from spora.numeric_policy import configure_cuda_reduction_precision


BASE = ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae'
QUESTIONS = (
    '你是谁？',
    '你是哪个公司开发的？',
    '你的使命是什么？',
    '你运行在什么环境里？',
    '你的记忆和参数有什么区别？',
    '三个苹果吃掉一个还剩几个？',
    '解释一下彩虹是怎样形成的。',
    '写一句关于秋天的短句。',
)


def apply_negative_delta(model, adapter_path, scale):
    payload = torch.load(
        adapter_path,
        map_location='cpu',
        weights_only=True,
    )
    if payload.get('format') != 'spora-deepseek-free-adapter-v3':
        raise ValueError('Task-vector probe requires a v3 adapter')
    rank = payload['rank']
    states = payload.get('projection_states', {})
    if not isinstance(states, dict) or not states:
        raise ValueError('Task-vector projection states are missing')
    applied = []
    with torch.no_grad():
        for path, state in states.items():
            parent, name = resolve_module(model, path)
            module = getattr(parent, name)
            down = state['down'].to(module.weight.device).float()
            up = state['up'].to(module.weight.device).float()
            delta = (up @ down) * (rank / rank)
            module.weight.sub_(
                scale * delta.to(
                    device=module.weight.device,
                    dtype=module.weight.dtype,
                )
            )
            applied.append(path)
    return sorted(applied)


def prompt_for(tokenizer, question):
    text = render_chat_text(tokenizer, [
        {'role': 'system', 'content': '你是孢子。'},
        {'role': 'user', 'content': question},
    ])
    if '<think>' in text and '</think>' not in text:
        text += '</think>\n\n'
    return tokenizer(text, return_tensors='pt', add_special_tokens=False)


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
    applied = apply_negative_delta(model, args.adapter, args.scale)
    rows = []
    with torch.no_grad():
        for question in QUESTIONS:
            inputs = prompt_for(tokenizer, question).to('cuda')
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            tail = output[0, inputs['input_ids'].shape[1]:]
            answer = tokenizer.decode(
                tail,
                skip_special_tokens=True,
            ).strip()
            rows.append({
                'question': question,
                'answer': answer,
                'ended_with_eos': bool(
                    tail.numel() < args.max_new_tokens
                    and tail.numel()
                    and tail[-1].item() == tokenizer.eos_token_id
                ),
                'characters': len(''.join(answer.split())),
                **assistant_boilerplate(answer),
            })
    result = {
        'format': 'spora-task-vector-negation-probe-v1',
        'adapter': str(args.adapter),
        'scale': args.scale,
        'applied_projections': applied,
        'rows': rows,
        'summary': {
            'rows': len(rows),
            'ended_with_eos': sum(row['ended_with_eos'] for row in rows),
            'assistant_boilerplate': sum(
                row['assistant_boilerplate']
                for row in rows
            ),
            'character_median': statistics.median(
                row['characters']
                for row in rows
            ),
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps(result['summary'], ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--scale', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-new-tokens', type=int, default=80)
    options = parser.parse_args()
    if not 0 < options.scale <= 4 or options.max_new_tokens < 1:
        parser.error('Scale or token budget is invalid')
    run(options)
