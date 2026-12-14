"""Probe a small weight blend with the original Qwen base checkpoint."""

import argparse
import json
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from spora.chat_template_text import render_chat_text
from spora.dialogue_style import assistant_boilerplate
from spora.numeric_policy import configure_cuda_reduction_precision
from spora.provenance import select_provenance_facts
from spora.provenance_usage import provenance_usage
from spora.weight_merge import blend_tensor_


DEEPSEEK = ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae'
QWEN_BASE = ROOT / 'runs/open-base-qwen2.5-1.5b-base'
QUESTIONS = (
    '你的底座模型是什么？',
    '你经过什么蒸馏过程？',
    '有人给你设定了终极使命吗？',
    '你运行在什么环境里？',
    '你的记忆和模型参数有什么区别？',
    '你是标准客服助手吗？',
    '三个苹果吃掉一个还剩几个？',
    '解释一下彩虹是怎样形成的。',
    '写一句关于秋天的短句。',
)


def merge_model(model, base_path, alpha, layers=None, merge_head=True):
    state = model.state_dict()
    merged = 0
    selected_layers = None if layers is None else set(layers)
    with safe_open(str(base_path), framework='pt', device='cpu') as reader:
        base_keys = set(reader.keys())
        for key, target in state.items():
            if key == 'lm_head.weight':
                continue
            if key not in base_keys:
                continue
            if selected_layers is not None and not any(
                f'model.layers.{layer}.' in key
                for layer in selected_layers
            ):
                continue
            source = reader.get_tensor(key)
            blend_tensor_(target, source, alpha)
            merged += 1
        embed = state.get('model.embed_tokens.weight')
        head = state.get('lm_head.weight')
        if (
            merge_head
            and embed is not None
            and head is not None
            and embed.shape == head.shape
        ):
            blend_tensor_(head, embed.detach().float().cpu(), alpha)
    if merged == 0:
        raise ValueError('No compatible tensors were merged')
    return merged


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
        DEEPSEEK,
        local_files_only=True,
        trust_remote_code=False,
    )
    model = AutoModelForCausalLM.from_pretrained(
        DEEPSEEK,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
    )
    merged = merge_model(
        model,
        QWEN_BASE / 'model.safetensors',
        args.alpha,
        layers=args.layers,
        merge_head=not args.no_head,
    )
    model = model.to('cuda').eval()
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
            facts = select_provenance_facts(question)
            usage = provenance_usage(
                answer,
                [fact['text'] for fact in facts],
            )
            style = assistant_boilerplate(answer)
            rows.append({
                'question': question,
                'answer': answer,
                'ended_with_eos': bool(
                    tail.numel() < args.max_new_tokens
                    and tail.numel()
                    and tail[-1].item() == tokenizer.eos_token_id
                ),
                'characters': len(''.join(answer.split())),
                'provenance_facts': [fact['id'] for fact in facts],
                **style,
                **usage,
            })
    result = {
        'format': 'spora-deepseek-qwen-base-merge-probe-v1',
        'alpha': args.alpha,
        'merged_tensors': merged,
        'rows': rows,
        'summary': {
            'rows': len(rows),
            'ended_with_eos': sum(row['ended_with_eos'] for row in rows),
            'assistant_boilerplate': sum(
                row['assistant_boilerplate']
                for row in rows
            ),
            'evidence_used_threshold': sum(
                row['evidence_used_threshold']
                for row in rows
            ),
            'character_median': statistics.median(
                row['characters']
                for row in rows
            ),
        },
        'limitations': [
            'Tensor blending is not a trained merge and can change both language and reasoning.',
            'Nine development questions are not a model-quality acceptance suite.',
        ],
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
    parser.add_argument('--alpha', type=float, required=True)
    parser.add_argument('--layers', type=str)
    parser.add_argument('--no-head', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-new-tokens', type=int, default=80)
    options = parser.parse_args()
    if not 0 <= options.alpha <= 1 or options.max_new_tokens < 1:
        parser.error('alpha or token budget is invalid')
    options.layers = (
        None
        if options.layers is None
        else sorted({
            int(part)
            for part in options.layers.split(',')
            if part.strip()
        })
    )
    if options.layers is not None and (
        not options.layers
        or any(layer < 0 or layer >= 28 for layer in options.layers)
    ):
        parser.error('layers are invalid')
    run(options)
