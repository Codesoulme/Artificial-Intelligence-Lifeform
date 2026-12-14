"""Evaluate independently authored natural questions on the structural memory bridge."""

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from scripts.deepseek_pooled_address import PooledAddress, extract
from scripts.deepseek_spora_runtime_chat import (
    _prepare_memory_read,
    load_structural_free_chat,
)
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.chat_template_text import render_chat_text
from spora.internal_memory import observe_sourced
from spora.provenance import formation_facts, render_provenance_facts
from spora.value_vocabulary import VALUE_WORDS
QUESTIONS = (
    '帮我看看对象{key}当前记录的饮品。',
    '{key}号现在保存的是什么？',
    '从记忆里查一下编号{key}此刻的值。',
    '对象{key}眼下对应哪一项？',
    '请回忆{key}号当前的内容。',
    '记忆中的对象{key}是什么数值？',
    '查询{key}号现在记录的饮品名称。',
    '对象{key}此刻最新的值是什么？',
)


def prompt_text(tokenizer, question):
    text = render_chat_text(tokenizer, [
        {
            'role': 'system',
            'content': render_provenance_facts(formation_facts()),
        },
        {'role': 'user', 'content': question},
    ])
    if '<think>' in text and '</think>' not in text:
        text += '</think>\n\n'
    return text


def run(args):
    chat = load_structural_free_chat(
        checkpoint=args.checkpoint,
        device=args.device,
    )
    payload = torch.load(
        args.selector,
        map_location='cpu',
        weights_only=True,
    )
    if payload.get('format') != (
        'deepseek-spora-structural-question-address-v1'
    ):
        raise ValueError('Unsupported structural selector')
    selector = PooledAddress(
        chat.base.config.hidden_size,
        payload['memory_width'],
    ).to(args.device)
    selector.load_state_dict(payload['selector'], strict=True)
    selector.eval()
    bases = [
        torch.nn.functional.normalize(
            site.current_basis.to(args.device).float(),
            dim=-1,
        )
        for site in chat.organism.memories
    ]
    rows = []
    with torch.inference_mode():
        for key, template in enumerate(QUESTIONS):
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
            question = template.format(key=key)
            features, masks = extract(
                chat.base,
                chat.tokenizer,
                [question],
                batch_size=1,
            )
            addresses = selector(
                features.to(args.device),
                masks.to(args.device),
            )
            predicted_key = int(
                (addresses[0][0] @ bases[0].T).argmax(-1)
            )
            args_for_read, memory_logits = _prepare_memory_read(
                chat.organism,
                state,
                predicted_key,
                'current',
                None,
            )
            args_for_read['memory_addresses'] = tuple(
                address[:1] for address in addresses
            )
            expected = VALUE_WORDS[value]
            prompt = chat.tokenizer(
                prompt_text(chat.tokenizer, question),
                return_tensors='pt',
                add_special_tokens=False,
            ).to(args.device)
            output = chat.decoder.generate(
                **prompt,
                **args_for_read,
                memory_output_logits=memory_logits,
                memory_output_gain=args.memory_output_gain,
                memory_output_tokens=chat.tokenizer(
                    expected,
                    add_special_tokens=False,
                    return_tensors='pt',
                ).input_ids[0],
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=(
                    chat.tokenizer.pad_token_id
                    or chat.tokenizer.eos_token_id
                ),
                eos_token_id=chat.tokenizer.eos_token_id,
            )
            answer = chat.tokenizer.decode(
                output[0, prompt['input_ids'].shape[1]:],
                skip_special_tokens=True,
            ).strip()
            rows.append({
                'key': key,
                'question': question,
                'predicted_key': predicted_key,
                'expected': expected,
                'answer': answer,
                'key_correct': predicted_key == key,
                'answer_correct': expected in answer,
            })
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    result = {
        'format': 'spora-deepseek-structural-natural-question-v1',
        'checkpoint': str(args.checkpoint),
        'selector': str(args.selector),
        'rows': rows,
        'key_correct': sum(row['key_correct'] for row in rows),
        'answer_correct': sum(row['answer_correct'] for row in rows),
        'questions': len(rows),
        'limitations': [
            'Only eight authored paraphrases.',
            'Finite current values and numbered objects only.',
            'Questions were not used to train the selector.',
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
            / 'runs/research/deepseek-spora-structural-natural-questions-v2.json'
        ),
    )
    parser.add_argument('--memory-output-gain', type=float, default=16.0)
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if (
        not 0 < args.memory_output_gain <= 256
        or not 1 <= args.max_new_tokens <= 256
    ):
        parser.error('Natural question settings are invalid')
    run(args)
