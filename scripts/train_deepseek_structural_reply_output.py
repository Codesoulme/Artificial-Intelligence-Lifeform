"""Train a multi-step memory reply output head on the functional SPORA checkpoint."""

import argparse
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch.nn import functional as F

from scripts.deepseek_spora_runtime_chat import load_structural_free_chat
from scripts.spora_unknown_state_probe import fresh_controlled_state
from spora.chat_template_text import render_chat_text
from spora.growing import query
from spora.integrated_checkpoint import save_integrated
from spora.internal_memory import observe_sourced
from spora.memory_reply import MemoryReplyAdapter
from spora.provenance import formation_facts, render_provenance_facts
from spora.value_vocabulary import VALUE_WORDS


PROMPTS = (
    '记录显示对象{key}当前的值是什么？请直接回答。',
    '请读取对象{key}现在保存的数值。',
    '对象{key}此刻的值是多少？',
)


def file_sha(path):
    digest = __import__('hashlib').sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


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


def controlled_state(organism, key, value):
    state = fresh_controlled_state(organism)
    state, decision = observe_sourced(
        organism,
        state,
        key,
        value,
        'direct',
        1.0,
    )
    if not decision['current_write']:
        raise ValueError('Controlled value write was rejected')
    return state


def memory_logits(organism, state, key):
    device = next(organism.parameters()).device
    keys = torch.tensor([key], dtype=torch.long, device=device)
    zeros = torch.zeros_like(keys)
    return query(organism, state, keys, zeros, zeros).detach()


def run(args):
    if args.output.exists():
        raise FileExistsError('Preserve previous structural reply output training')
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    started = time.perf_counter()
    chat = load_structural_free_chat(
        checkpoint=args.checkpoint,
        device='cuda',
    )
    key = 3
    adapter = MemoryReplyAdapter(
        chat.organism.config.value_count,
        chat.base.config.vocab_size,
        steps=args.steps_out,
        rank=args.rank,
    ).to('cuda')
    adapter.train()
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=args.learning_rate,
        weight_decay=0.0001,
    )
    rows = []
    for value, word in enumerate(VALUE_WORDS):
        state = controlled_state(chat.organism, key, value)
        logits = memory_logits(chat.organism, state, key)
        target_ids = chat.tokenizer(
            word,
            add_special_tokens=False,
            return_tensors='pt',
        ).input_ids.to('cuda')[0]
        if target_ids.numel() > args.steps_out:
            raise ValueError(f'Value needs too many output steps: {word}')
        for template in PROMPTS:
            question = template.format(key=key)
            prompt_ids = chat.tokenizer(
                prompt_text(chat.tokenizer, question),
                return_tensors='pt',
                add_special_tokens=False,
            ).input_ids.to('cuda')[0]
            rows.append({
                'value': value,
                'word': word,
                'question': question,
                'prompt_ids': prompt_ids,
                'target_ids': target_ids,
                'memory_logits': logits,
                'state': state,
            })
    trace = []
    for step in range(args.steps):
        row = rows[step % len(rows)]
        prompt_ids = row['prompt_ids']
        target_ids = row['target_ids']
        input_ids = torch.cat((prompt_ids, target_ids))[None]
        with torch.no_grad():
            logits = chat.base(
                input_ids=input_ids,
                use_cache=False,
            ).logits[0]
        start = prompt_ids.numel() - 1
        selected = logits[start:start + target_ids.numel()].float()
        bias = adapter(row['memory_logits']).float()[0]
        selected = selected + bias[:target_ids.numel()]
        loss = F.cross_entropy(selected, target_ids)
        loss = loss + 0.0001 * sum(
            head.value_to_rank.weight.square().mean()
            for head in adapter.heads
        )
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite reply output loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            adapter.parameters(),
            5.,
            error_if_nonfinite=True,
        )
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == args.steps:
            entry = {
                'step': step + 1,
                'loss': float(loss.detach()),
                'value': row['value'],
            }
            trace.append(entry)
            print(json.dumps(entry), flush=True)
    adapter.eval()
    evaluation = []
    with torch.inference_mode():
        for row in rows:
            prompt_ids = row['prompt_ids']
            target_ids = row['target_ids']
            input_ids = torch.cat((prompt_ids, target_ids))[None]
            logits = chat.base(
                input_ids=input_ids,
                use_cache=False,
            ).logits[0]
            start = prompt_ids.numel() - 1
            selected = logits[start:start + target_ids.numel()].float()
            bias = adapter(row['memory_logits']).float()[0]
            predicted = (
                selected + bias[:target_ids.numel()]
            ).argmax(-1)
            evaluation.append({
                'value': row['value'],
                'word': row['word'],
                'question': row['question'],
                'expected_tokens': target_ids.tolist(),
                'predicted_tokens': predicted.tolist(),
                'exact_tokens': torch.equal(
                    predicted,
                    target_ids,
                ),
            })
    args.output.mkdir(parents=True, exist_ok=False)
    adapter_path = args.output / 'reply_adapter.pt'
    torch.save({
        'format': MemoryReplyAdapter.format,
        'config': adapter.config_dict(),
        'state': {
            key: value.detach().cpu()
            for key, value in adapter.state_dict().items()
        },
        'base_sha256': file_sha(
            ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae/model.safetensors'
        ),
        'structural_checkpoint_sha256': file_sha(args.checkpoint),
    }, adapter_path)
    chat.decoder.output_adapter = adapter
    checkpoint_path = args.output / 'integrated.pt'
    save_integrated(
        checkpoint_path,
        chat.organism,
        chat.state,
        chat.decoder.reader,
        ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae',
        chat.decoder.layer_indices,
        output_adapter=adapter,
    )
    result = {
        'format': 'spora-deepseek-structural-reply-output-v2',
        'source_checkpoint': str(args.checkpoint),
        'source_sha256': file_sha(args.checkpoint),
        'output_checkpoint': str(checkpoint_path),
        'output_checkpoint_sha256': file_sha(checkpoint_path),
        'adapter_sha256': file_sha(adapter_path),
        'steps_out': args.steps_out,
        'rank': args.rank,
        'training_steps': args.steps,
        'learning_rate': args.learning_rate,
        'value_words': list(VALUE_WORDS),
        'trained_values': list(range(len(VALUE_WORDS))),
        'correct_sequences': sum(row['exact_tokens'] for row in evaluation),
        'rows': len(evaluation),
        'accuracy': sum(row['exact_tokens'] for row in evaluation) / len(evaluation),
        'trace': trace,
        'evaluation': evaluation,
        'seconds': time.perf_counter() - started,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'Only values 0..7 are trained; value 16 remains unknown.',
            'Multi-step top-1 is measured under teacher-forced prefixes.',
            'Full generated-answer correctness is a separate evaluation.',
        ],
    }
    (args.output / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'correct_sequences': result['correct_sequences'],
        'rows': result['rows'],
        'accuracy': result['accuracy'],
        'output_checkpoint_sha256': result['output_checkpoint_sha256'],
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
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--steps-out', type=int, default=4)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=71405)
    args = parser.parse_args()
    if (
        args.steps < 1
        or not 1 <= args.steps_out <= 8
        or args.rank < 1
        or not 0 < args.learning_rate <= 0.1
    ):
        parser.error('Reply output settings are invalid')
    run(args)
