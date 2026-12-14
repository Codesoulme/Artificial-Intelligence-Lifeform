"""Train a low-rank sequence preference adapter on material candidate pairs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train_deepseek_grounded_adapter import (
    DEFAULT_REPLAY,
    build_samples,
    load_conversations,
    target_loss,
)
from spora.candidate_preference import preference_pairs
from spora.chat_template_text import render_chat_text
from spora.free_adapter import FORMAT_V3, resolve_module
from spora.numeric_policy import configure_cuda_reduction_precision
from spora.provenance import formation_facts, render_provenance_facts
from spora.research_lowrank_residual import ZeroInitLowRankLinear


BASE = ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae'
LAYERS = (18, 20, 22, 24, 26, 27)
TARGETS = (
    'self_attn.q_proj',
    'self_attn.k_proj',
    'self_attn.v_proj',
    'self_attn.o_proj',
    'mlp.gate_proj',
    'mlp.up_proj',
    'mlp.down_proj',
)


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_events(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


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


def sequence_logprobability_batch(model, tokenizer, question, answers):
    prompt_ids = tokenizer(
        prompt_text(tokenizer, question),
        return_tensors='pt',
        add_special_tokens=False,
    )['input_ids'][0]
    answer_rows = [
        tokenizer(
            answer + tokenizer.eos_token,
            return_tensors='pt',
            add_special_tokens=False,
        )['input_ids'][0]
        for answer in answers
    ]
    if (
        any(row.numel() < 1 for row in answer_rows)
        or any(prompt_ids.numel() + row.numel() > 512 for row in answer_rows)
    ):
        return None
    rows = [torch.cat((prompt_ids, row)) for row in answer_rows]
    max_length = max(row.numel() for row in rows)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    input_ids = torch.full(
        (len(rows), max_length),
        pad_id,
        dtype=torch.long,
    )
    attention_mask = torch.zeros_like(input_ids)
    for index, row in enumerate(rows):
        input_ids[index, :row.numel()] = row
        attention_mask[index, :row.numel()] = 1
    input_ids = input_ids.to('cuda')
    attention_mask = attention_mask.to('cuda')
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    logits = output.logits[:, :-1].float()
    targets = input_ids[:, 1:]
    values = []
    for index, answer_ids in enumerate(answer_rows):
        losses = F.cross_entropy(
            logits[index],
            targets[index],
            reduction='none',
        )
        start = prompt_ids.numel() - 1
        answer_losses = losses[start:start + answer_ids.numel()]
        if answer_losses.numel() != answer_ids.numel():
            raise ValueError('Preference answer loss length mismatch')
        values.append(-answer_losses.mean())
    return torch.stack(values)


def pair_accuracy(model, tokenizer, pairs):
    correct = 0
    rows = []
    for pair in pairs:
        with torch.no_grad():
            values = sequence_logprobability_batch(
                model,
                tokenizer,
                pair['question'],
                [pair['chosen'], pair['rejected']],
            )
        if values is None:
            continue
        chosen = float(values[0])
        rejected = float(values[1])
        passed = chosen > rejected
        correct += passed
        rows.append({
            'chosen_logp': chosen,
            'rejected_logp': rejected,
            'passed': passed,
        })
    return {
        'pairs': len(rows),
        'correct': correct,
        'accuracy': correct / len(rows) if rows else 0.0,
        'rows': rows,
    }


def preference_loss(model, tokenizer, pair):
    values = sequence_logprobability_batch(
        model,
        tokenizer,
        pair['question'],
        [pair['chosen'], pair['rejected']],
    )
    if values is None:
        return None
    difference = values[0] - values[1]
    return {
        'loss': F.softplus(-difference),
        'chosen_logp': float(values[0].detach()),
        'rejected_logp': float(values[1].detach()),
        'correct': float(difference.detach()) > 0,
    }


def make_adapters(model, rank):
    adapters = {}
    for index in LAYERS:
        layer = model.model.layers[index]
        for target in TARGETS:
            parent, name = resolve_module(layer, target)
            module = getattr(parent, name)
            if not isinstance(module, torch.nn.Linear):
                raise ValueError('Preference target is not linear')
            adapter = ZeroInitLowRankLinear(
                module,
                rank,
                parameter_dtype=torch.float32,
            )
            setattr(parent, name, adapter)
            adapters[f'model.layers.{index}.{target}'] = adapter
    return adapters


def run(args):
    configure_cuda_reduction_precision()
    started = time.perf_counter()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    train_pairs = [
        pair
        for pair in preference_pairs(load_events(args.train_events))
        if pair.get('material')
    ]
    dev_pairs = [
        pair
        for pair in preference_pairs(load_events(args.dev_events))
        if pair.get('material')
    ]
    if len(train_pairs) < args.min_train_pairs:
        raise ValueError('Too few material training pairs')
    if len(dev_pairs) < args.min_dev_pairs:
        raise ValueError('Too few material development pairs')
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
    model.requires_grad_(False)
    replay_conversations = []
    for path in DEFAULT_REPLAY[:2]:
        if Path(path).exists():
            replay_conversations.extend(load_conversations(path, 'replay'))
    replay_samples, _ = build_samples(
        replay_conversations[:96],
        tokenizer,
        args.max_length,
    )
    before = pair_accuracy(
        model,
        tokenizer,
        dev_pairs[:args.dev_limit],
    )
    adapters = make_adapters(model, args.rank)
    parameters = [
        parameter
        for adapter in adapters.values()
        for parameter in adapter.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.learning_rate,
        weight_decay=0.0,
    )
    generator = random.Random(args.seed)
    trace = []
    for adapter in adapters.values():
        adapter.train()
    for step in range(args.steps):
        use_replay = bool(replay_samples) and generator.random() < args.replay_ratio
        if use_replay:
            sample = replay_samples[generator.randrange(len(replay_samples))]
            loss = target_loss(model, sample, 'cuda')
            pair = None
        else:
            pair = train_pairs[generator.randrange(len(train_pairs))]
            preference = preference_loss(model, tokenizer, pair)
            if preference is None:
                continue
            loss = preference['loss']
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(
            parameters,
            1.0,
            error_if_nonfinite=True,
        ))
        optimizer.step()
        trace.append({
            'step': step + 1,
            'kind': 'replay' if use_replay else 'preference',
            'loss': float(loss.detach()),
            'grad': grad,
            'preference_correct': (
                None
                if use_replay
                else preference['correct']
            ),
            'chosen_logp': (
                None
                if use_replay
                else preference['chosen_logp']
            ),
            'rejected_logp': (
                None
                if use_replay
                else preference['rejected_logp']
            ),
        })
        if (step + 1) % 20 == 0:
            print(trace[-1], flush=True)
    for adapter in adapters.values():
        adapter.eval()
    after = pair_accuracy(
        model,
        tokenizer,
        dev_pairs[:args.dev_limit],
    )
    checkpoint = output / 'adapter.pt'
    torch.save({
        'format': FORMAT_V3,
        'rank': args.rank,
        'layer_indices': list(LAYERS),
        'layer_states': {},
        'projection_states': {
            name: {
                'down': adapter.down.detach().cpu(),
                'up': adapter.up.detach().cpu(),
            }
            for name, adapter in adapters.items()
        },
        'output_head_state': None,
        'base_sha256': file_sha(BASE / 'model.safetensors'),
        'prompt': render_provenance_facts(formation_facts()),
    }, checkpoint)
    result = {
        'format': 'spora-candidate-preference-adapter-v1',
        'steps': args.steps,
        'rank': args.rank,
        'learning_rate': args.learning_rate,
        'replay_ratio': args.replay_ratio,
        'replay_samples': len(replay_samples),
        'train_pairs': len(train_pairs),
        'dev_pairs': len(dev_pairs),
        'before_dev': before,
        'after_dev': after,
        'trace': trace,
        'adapter_sha256': file_sha(checkpoint),
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Chosen and rejected labels come from project_rubric_v1, not user choices.',
            'Pairwise sequence probability is not a semantic or moral judgment.',
            'The adapter remains isolated until generation and route regressions pass.',
        ],
    }
    (output / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'before_accuracy': before['accuracy'],
        'after_accuracy': after['accuracy'],
        'before_pairs': before['pairs'],
        'after_pairs': after['pairs'],
        'seconds': result['seconds'],
    }, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--train-events',
        type=Path,
        default=ROOT / 'data/spora-candidate-preference-rubric-train-v1.jsonl',
    )
    parser.add_argument(
        '--dev-events',
        type=Path,
        default=ROOT / 'data/spora-candidate-preference-rubric-dev-v1.jsonl',
    )
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--replay-ratio', type=float, default=0.5)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--dev-limit', type=int, default=26)
    parser.add_argument('--min-train-pairs', type=int, default=20)
    parser.add_argument('--min-dev-pairs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=71396)
    options = parser.parse_args()
    if (
        options.steps < 1
        or options.rank < 1
        or not 0 < options.learning_rate <= 0.01
        or not 0 <= options.replay_ratio <= 1
        or options.max_length < 128
        or options.dev_limit < 1
        or options.min_train_pairs < 1
        or options.min_dev_pairs < 1
    ):
        parser.error('Preference adapter settings are invalid')
    run(options)
