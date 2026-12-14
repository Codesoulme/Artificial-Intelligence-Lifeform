"""Train a 17-value output head for the functional DeepSeek SPORA checkpoint."""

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
from spora.integrated_checkpoint import save_integrated
from spora.internal_memory import observe_sourced
from spora.memory_output import MemoryOutputAdapter
from spora.provenance import formation_facts, render_provenance_facts
from spora.growing import query
from spora.value_vocabulary import VALUE_WORDS


PROMPTS = (
    '记录显示对象{key}当前的值是什么？请直接回答。',
    '请读取对象{key}现在保存的数值。',
    '对象{key}此刻的值是多少？',
)
TRAIN_VALUES = tuple(range(8))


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
        raise FileExistsError('Preserve previous structural output training')
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    started = time.perf_counter()
    chat = load_structural_free_chat(
        checkpoint=args.checkpoint,
        device='cuda',
    )
    if len(VALUE_WORDS) > chat.organism.config.value_count:
        raise ValueError('Value vocabulary exceeds the organism')
    key = 3
    adapter = MemoryOutputAdapter(
        chat.organism.config.value_count,
        chat.base.config.vocab_size,
        rank=args.rank,
    ).to('cuda')
    adapter.train()
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=args.learning_rate,
        weight_decay=0.0001,
    )
    rows = []
    for value in TRAIN_VALUES:
        state = controlled_state(chat.organism, key, value)
        logits = memory_logits(chat.organism, state, key)
        for template in PROMPTS:
            question = template.format(key=key)
            inputs = chat.tokenizer(
                prompt_text(chat.tokenizer, question),
                return_tensors='pt',
                add_special_tokens=False,
            ).to('cuda')
            with torch.no_grad():
                base_logits = chat.base(
                    **inputs,
                    use_cache=False,
                ).logits[0, -1].float()
            target_ids = chat.tokenizer(
                VALUE_WORDS[value],
                add_special_tokens=False,
                return_tensors='pt',
            ).input_ids.to('cuda')
            if target_ids.numel() < 1:
                raise ValueError('Value tokenization is empty')
            rows.append({
                'value': value,
                'question': question,
                'state': state,
                'memory_logits': logits,
                'base_logits': base_logits,
                'target': target_ids[0, 0],
            })
    trace = []
    for step in range(args.steps):
        row = rows[step % len(rows)]
        bias = adapter(row['memory_logits']).float()[0]
        loss = F.cross_entropy(
            (row['base_logits'] + bias)[None],
            row['target'][None],
        )
        loss = loss + 0.0001 * adapter.value_to_rank.weight.square().mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite value output loss')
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
            bias = adapter(row['memory_logits']).float()[0]
            top = int((row['base_logits'] + bias).argmax())
            expected = int(row['target'])
            evaluation.append({
                'value': row['value'],
                'question': row['question'],
                'expected_token': expected,
                'top_token': top,
                'correct': top == expected,
            })
    args.output.mkdir(parents=True, exist_ok=False)
    adapter_path = args.output / 'output_adapter.pt'
    torch.save({
        'format': 'spora-memory-output-adapter-v1',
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
        'format': 'spora-deepseek-structural-all-values-output-v1',
        'source_checkpoint': str(args.checkpoint),
        'source_sha256': file_sha(args.checkpoint),
        'output_checkpoint': str(checkpoint_path),
        'output_checkpoint_sha256': file_sha(checkpoint_path),
        'adapter_sha256': file_sha(adapter_path),
        'rank': args.rank,
        'steps': args.steps,
        'learning_rate': args.learning_rate,
        'value_count': chat.organism.config.value_count,
        'named_value_words': len(VALUE_WORDS),
        'trained_values': list(TRAIN_VALUES),
        'rows': len(rows),
        'correct_top1': sum(row['correct'] for row in evaluation),
        'accuracy': sum(row['correct'] for row in evaluation) / len(evaluation),
        'trace': trace,
        'evaluation': evaluation,
        'seconds': time.perf_counter() - started,
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'limitations': [
            'Only the first value token is supervised.',
            'The output adapter biases the first generation step only.',
            'Token top-1 is not yet full generated-answer correctness.',
        ],
    }
    (args.output / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'accuracy': result['accuracy'],
        'correct_top1': result['correct_top1'],
        'rows': result['rows'],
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
    parser.add_argument('--rank', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=71404)
    args = parser.parse_args()
    if (
        args.steps < 1
        or args.rank < 1
        or not 0 < args.learning_rate <= 0.1
    ):
        parser.error('Value output settings are invalid')
    run(args)
