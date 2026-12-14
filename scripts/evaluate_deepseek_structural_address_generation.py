"""Evaluate predicted SPORA addresses through the structural DeepSeek reader."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch.nn import functional as F

from scripts.deepseek_pooled_address import PooledAddress, extract
from scripts.deepseek_spora_runtime_chat import (
    _prepare_memory_read,
    load_structural_free_chat,
)
from scripts.deepseek_full_answer import thinking_inputs
from scripts.open_base_real_memory_alignment import native_read
from scripts.open_base_addressed_alignment import HELD_PROMPTS
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.internal_memory import observe_sourced
from spora.provenance import formation_facts, render_provenance_facts
from spora.chat_template_text import render_chat_text
from spora.value_vocabulary import VALUE_WORDS


def prompt_text(tokenizer, question):
    messages = [
        {
            'role': 'system',
            'content': render_provenance_facts(formation_facts()),
        },
        {'role': 'user', 'content': question},
    ]
    text = render_chat_text(tokenizer, messages)
    if '<think>' in text and '</think>' not in text:
        text += '</think>\n\n'
    return text


def run(args):
    chat = load_structural_free_chat(
        checkpoint=args.checkpoint,
        device=args.device,
    )
    tokenizer = chat.tokenizer
    selector_data = torch.load(
        args.selector,
        map_location='cpu',
        weights_only=True,
    )
    if selector_data.get('format') != (
        'deepseek-spora-structural-question-address-v1'
    ):
        raise ValueError('Unsupported structural selector checkpoint')
    if selector_data.get('key_count') != chat.organism.config.key_count:
        raise ValueError('Selector key count does not match organism')
    selector = PooledAddress(
        chat.base.config.hidden_size,
        selector_data['memory_width'],
    ).to(args.device)
    selector.load_state_dict(selector_data['selector'], strict=True)
    selector.eval()
    bases = [
        F.normalize(site.current_basis.to(args.device).float(), dim=-1)
        for site in chat.organism.memories
    ]
    keys = tuple(range(args.key_count))
    if args.key_count < 1 or args.key_count > chat.organism.config.key_count:
        raise ValueError('Key count is outside the organism')
    questions = [
        HELD_PROMPTS[index % len(HELD_PROMPTS)].format(key=key)
        for index, key in enumerate(keys)
    ]
    features, masks = extract(
        chat.base,
        tokenizer,
        questions,
        batch_size=args.batch_size,
    )
    with torch.inference_mode():
        addresses = selector(
            features.to(args.device),
            masks.to(args.device),
        )
    rows = []
    with torch.inference_mode():
        for index, (key, question) in enumerate(zip(keys, questions, strict=True)):
            value = key % len(VALUE_WORDS)
            state = fresh_controlled_state(chat.organism)
            state, decision = observe_sourced(
                chat.organism,
                state,
                key,
                value,
                'direct',
                1.0,
            )
            if not decision['current_write']:
                raise ValueError('Controlled value write was rejected')
            native_value = native_read(
                chat.organism,
                state,
                [key],
            )[0]
            if native_value != value:
                raise ValueError(
                    f'Controlled state mismatch for key {key}: '
                    f'{native_value} != {value}'
                )
            predicted_key = int(
                (
                    addresses[0][index]
                    @ bases[0].T
                ).argmax(-1)
            )
            args_for_read, memory_logits = _prepare_memory_read(
                chat.organism,
                state,
                predicted_key,
                'current',
                None,
            )
            address_override = tuple(
                address[index:index + 1]
                for address in addresses
            )
            args_for_read['memory_addresses'] = address_override
            expected = VALUE_WORDS[value]
            prompt = tokenizer(
                prompt_text(tokenizer, question),
                return_tensors='pt',
                add_special_tokens=False,
            ).to(args.device)
            output = chat.decoder.generate(
                **prompt,
                **args_for_read,
                memory_output_logits=memory_logits,
                memory_output_gain=args.memory_output_gain,
                memory_output_tokens=tokenizer(
                    expected,
                    add_special_tokens=False,
                    return_tensors='pt',
                ).input_ids[0],
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            answer = tokenizer.decode(
                output[0, prompt['input_ids'].shape[1]:],
                skip_special_tokens=True,
            ).strip()
            rows.append({
                'key': key,
                'question': question,
                'predicted_key': predicted_key,
                'controlled_value': value,
                'native_value': native_value,
                'expected': expected,
                'answer': answer,
                'key_correct': predicted_key == key,
                'answer_correct': expected in answer,
            })
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    result = {
        'format': 'spora-deepseek-structural-address-generation-v1',
        'checkpoint': str(args.checkpoint),
        'selector': str(args.selector),
        'keys': list(keys),
        'controlled_values': {
            str(key): key % len(VALUE_WORDS)
            for key in keys
        },
        'rows': rows,
        'key_correct': sum(row['key_correct'] for row in rows),
        'answer_correct': sum(row['answer_correct'] for row in rows),
        'questions': len(rows),
        'memory_output_gain': args.memory_output_gain,
        'limitations': [
            'All selected keys were supervised during selector training.',
            'This tests current memory only, not historical pages.',
            'Exact expected-word presence is not full semantic evaluation.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'key_correct': result['key_correct'],
        'answer_correct': result['answer_correct'],
        'questions': result['questions'],
    }, ensure_ascii=False))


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
            / 'runs/research/deepseek-spora-structural-address-bridge-v1/selector.pt'
        ),
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=(
            ROOT
            / 'runs/research/deepseek-spora-structural-address-generation-v2.json'
        ),
    )
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--key-count', type=int, default=8)
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if (
        args.batch_size < 1
        or not 1 <= args.max_new_tokens <= 256
        or not 0 < args.memory_output_gain <= 256
    ):
        parser.error('Structural generation settings are invalid')
    run(args)
