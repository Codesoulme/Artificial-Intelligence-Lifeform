"""Train frozen-backbone layer adapters on grounded Chinese dialogue."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from spora.chat_template_text import render_chat_text
from spora.conversation_metrics import repetition_metrics
from spora.dialogue_style import assistant_boilerplate
from spora.free_adapter import (
    FORMAT_V2,
    FORMAT_V3,
    ZeroInitLowRankLayerResidual,
    resolve_module,
)
from spora.numeric_policy import configure_cuda_reduction_precision
from spora.provenance import formation_facts, render_provenance_facts
from spora.research_lowrank_residual import ZeroInitLowRankLinear


BASE = ROOT / 'runs/open-base-deepseek-r1-1.5b-ad9f0ae'
PROMPT = render_provenance_facts(formation_facts())
DEFAULT_TRAIN = (
    ROOT / 'data/spora-grounded-dialogue-train-v1-20261212.json',
)
DEFAULT_DEV = ROOT / 'data/spora-grounded-dialogue-dev-v1-20261212.json'
DEFAULT_REPLAY = (
    ROOT / 'data/oasst1-reviewed-open-chat-v1-20261212.json',
    ROOT / 'data/dialogue-preservation-replay-v1-20261212.json',
    ROOT / 'data/dialogue-long-history-replay-v1-20261212.json',
)
SHORT_CATEGORIES = {
    'arithmetic',
    'format',
    'item',
    'role',
    'unknown',
}
NEGATIVE_ANSWER = '作为AI助手，我无法直接回答，请提供更多信息。'


def file_sha(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _messages_from_lessons(lessons):
    if not isinstance(lessons, list):
        raise ValueError('Dialogue lessons must be a list')
    messages = []
    for lesson in lessons:
        if not isinstance(lesson, list) or len(lesson) != 2:
            raise ValueError('Each lesson must contain one user/assistant pair')
        question, answer = lesson
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Dialogue question must be nonempty text')
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError('Dialogue answer must be nonempty text')
        messages.extend([
            {'role': 'user', 'content': question},
            {'role': 'assistant', 'content': answer},
        ])
    return messages


def load_conversations(path, source_group='train', max_conversations=None):
    path = Path(path)
    if path.suffix == '.jsonl':
        conversations = []
        with path.open(encoding='utf-8') as stream:
            for index, line in enumerate(stream):
                if not line.strip():
                    continue
                payload = json.loads(line)
                messages = payload.get('messages')
                if not isinstance(messages, list) or not messages:
                    raise ValueError('Dialogue JSONL row has no messages')
                conversations.append({
                    'id': f'{path.stem}-{index}',
                    'category': payload.get('category', 'broad_replay'),
                    'messages': messages,
                    'source': str(path),
                    'source_group': source_group,
                })
                if (
                    max_conversations is not None
                    and len(conversations) >= max_conversations
                ):
                    break
        return conversations
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError('Dialogue payload must be an object')
    if isinstance(payload.get('examples'), list):
        result = []
        for index, example in enumerate(payload['examples']):
            messages = example.get('messages') if isinstance(example, dict) else None
            if not isinstance(messages, list) or not messages:
                raise ValueError('Grounded dialogue example has no messages')
            result.append({
                'id': f'{Path(path).stem}-{index}',
                'category': example.get('category', 'grounded'),
                'messages': messages,
                'source': str(path),
                'source_group': source_group,
            })
        return result
    if isinstance(payload.get('training'), list):
        return [
            {
                'id': f'{Path(path).stem}-{index}',
                'category': 'open_chat',
                'messages': _messages_from_lessons(lessons),
                'source': str(path),
                'source_group': source_group,
            }
            for index, lessons in enumerate(payload['training'])
        ]
    raise ValueError('Unsupported dialogue payload')


def closed_think_prompt(tokenizer, messages):
    text = render_chat_text(tokenizer, messages)
    if '<think>' in text and '</think>' not in text:
        text += '</think>\n\n'
    return text


def build_samples(
    conversations,
    tokenizer,
    max_length=512,
    *,
    target_scope='all',
):
    if target_scope not in {'all', 'final'}:
        raise ValueError('Target scope must be all or final')
    samples = []
    skipped = 0
    prompt_ids_cache = {}
    answer_ids_cache = {}
    for conversation in conversations:
        history = []
        messages = conversation['messages']
        final_assistant = max(
            (
                index
                for index, message in enumerate(messages)
                if message.get('role') == 'assistant'
            ),
            default=None,
        )
        for index, message in enumerate(messages):
            role = message.get('role')
            content = message.get('content')
            if role not in {'user', 'assistant'}:
                raise ValueError('Dialogue role is invalid')
            if not isinstance(content, str) or not content.strip():
                raise ValueError('Dialogue content must be nonempty text')
            if role == 'user':
                history.append({'role': 'user', 'content': content})
                continue
            if target_scope == 'final' and index != final_assistant:
                history.append({'role': 'assistant', 'content': content})
                continue
            prompt_messages = [
                {'role': 'system', 'content': PROMPT},
                *history,
            ]
            prompt_key = tuple(
                (item['role'], item['content'])
                for item in prompt_messages
            )
            prompt_ids = prompt_ids_cache.get(prompt_key)
            if prompt_ids is None:
                prompt = closed_think_prompt(tokenizer, prompt_messages)
                prompt_ids = tokenizer(
                    prompt,
                    return_tensors='pt',
                    add_special_tokens=False,
                )['input_ids'][0]
                prompt_ids_cache[prompt_key] = prompt_ids
            answer = content + tokenizer.eos_token
            answer_ids = answer_ids_cache.get(answer)
            if answer_ids is None:
                answer_ids = tokenizer(
                    answer,
                    return_tensors='pt',
                    add_special_tokens=False,
                )['input_ids'][0]
                answer_ids_cache[answer] = answer_ids
            if len(prompt_ids) + len(answer_ids) <= max_length:
                samples.append({
                    'id': conversation['id'],
                    'category': conversation['category'],
                    'source_group': conversation.get(
                        'source_group',
                        'train',
                    ),
                    'prompt_ids': prompt_ids,
                    'answer_ids': answer_ids,
                })
            else:
                skipped += 1
            history.append({'role': 'assistant', 'content': content})
    return samples, skipped


def build_final_prompts(conversations, tokenizer, limit=None):
    prompts = []
    for conversation in conversations:
        messages = []
        expected = None
        for message in conversation['messages']:
            messages.append(message)
            if message.get('role') == 'assistant':
                expected = message['content']
        if expected is None:
            continue
        prompt = closed_think_prompt(
            tokenizer,
            [{'role': 'system', 'content': PROMPT}, *messages[:-1]],
        )
        prompts.append({
            'id': conversation['id'],
            'category': conversation['category'],
            'prompt': prompt,
            'expected': expected,
        })
    if limit is not None and len(prompts) > limit:
        ordered = sorted(
            prompts,
            key=lambda row: (row['category'], row['id']),
        )
        buckets = {}
        for row in ordered:
            buckets.setdefault(row['category'], []).append(row)
        selected = []
        offset = 0
        while len(selected) < limit:
            added = False
            for category in sorted(buckets):
                if offset < len(buckets[category]) and len(selected) < limit:
                    selected.append(buckets[category][offset])
                    added = True
            if not added:
                break
            offset += 1
        prompts = selected
    return prompts


def batch_tensor(sample, device):
    prompt_ids = sample['prompt_ids']
    answer_ids = sample['answer_ids']
    input_ids = torch.cat([prompt_ids, answer_ids]).unsqueeze(0).to(device)
    return input_ids, len(prompt_ids), answer_ids.to(device)


def target_loss(model, sample, device):
    input_ids, prompt_length, target_ids = batch_tensor(sample, device)
    with torch.autocast('cuda', dtype=torch.float16):
        logits = model(
            input_ids=input_ids,
            use_cache=False,
        ).logits
    selected = logits[0, prompt_length - 1:-1].float()
    return F.cross_entropy(selected, target_ids)


def negative_target_loss(model, tokenizer, sample, device, text):
    answer_ids = tokenizer(
        text + tokenizer.eos_token,
        return_tensors='pt',
        add_special_tokens=False,
    )['input_ids'][0]
    negative_sample = {
        'prompt_ids': sample['prompt_ids'],
        'answer_ids': answer_ids,
    }
    return target_loss(model, negative_sample, device)


def adapter_parameters(adapters):
    return [
        parameter
        for adapter in adapters
        for parameter in adapter.parameters()
        if parameter.requires_grad
    ]


def initialize_projection_adapters(adapters, path, base_sha256, scale):
    """Initialize with a negative low-rank task vector without fixed answers."""

    if not 0 < scale <= 4:
        raise ValueError('Initialization scale must be between zero and four')
    payload = torch.load(
        Path(path),
        map_location='cpu',
        weights_only=True,
    )
    if payload.get('format') != FORMAT_V3:
        raise ValueError('Initialization adapter must use v3')
    if payload.get('base_sha256') != base_sha256:
        raise ValueError('Initialization adapter base mismatch')
    states = payload.get('projection_states')
    if not isinstance(states, dict) or set(states) != set(adapters):
        raise ValueError('Initialization projection inventory mismatch')
    with torch.no_grad():
        for name, adapter in adapters.items():
            state = states[name]
            if (
                not isinstance(state, dict)
                or set(state) != {'down', 'up'}
                or state['down'].shape != adapter.down.shape
                or state['up'].shape != adapter.up.shape
            ):
                raise ValueError('Initialization projection shape mismatch')
            adapter.down.copy_(state['down'])
            adapter.up.copy_(-float(scale) * state['up'])
    return sorted(adapters)


def generate(model, tokenizer, prompt, device, max_new_tokens):
    inputs = tokenizer(
        prompt,
        return_tensors='pt',
        add_special_tokens=False,
    ).to(device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    tail = output[0, inputs['input_ids'].shape[1]:]
    ended = bool(
        tail.numel()
        and tail.numel() < max_new_tokens
        and tail[-1].item() == tokenizer.eos_token_id
    )
    text = tokenizer.decode(tail, skip_special_tokens=True).strip()
    return text, ended


def normalized_answer(text):
    return ''.join(
        character
        for character in text.strip().lower()
        if character.isalnum()
    )


def evaluate(
    model,
    tokenizer,
    prompts,
    device,
    max_new_tokens,
):
    rows = []
    started = time.perf_counter()
    for prompt in prompts:
        text, ended = generate(
            model,
            tokenizer,
            prompt['prompt'],
            device,
            max_new_tokens,
        )
        metrics = repetition_metrics(text)
        style = assistant_boilerplate(text)
        expected = normalized_answer(prompt['expected'])
        actual = normalized_answer(text)
        rows.append({
            **prompt,
            'answer': text,
            'ended_with_eos': ended,
            'characters': len(''.join(text.split())),
            **metrics,
            **style,
            'short_answer_contains': (
                prompt['category'] in SHORT_CATEGORIES
                and bool(expected)
                and expected in actual
            ),
        })
    lengths = [row['characters'] for row in rows]
    short_rows = [
        row
        for row in rows
        if row['category'] in SHORT_CATEGORIES
    ]
    return {
        'rows': rows,
        'summary': {
            'prompts': len(rows),
            'ended_with_eos': sum(row['ended_with_eos'] for row in rows),
            'obvious_loops': sum(row['obvious_loop'] for row in rows),
            'mean_4gram_repeat_fraction': (
                sum(row['repeated_4gram_fraction'] for row in rows)
                / len(rows)
                if rows
                else 0.0
            ),
            'character_median': (
                statistics.median(lengths)
                if lengths
                else 0
            ),
            'empty_answers': sum(not row['answer'] for row in rows),
            'assistant_boilerplate': sum(
                row['assistant_boilerplate']
                for row in rows
            ),
            'short_answer_contains': sum(
                row['short_answer_contains']
                for row in short_rows
            ),
            'short_answer_prompts': len(short_rows),
            'seconds': time.perf_counter() - started,
        },
    }


def run(args):
    configure_cuda_reduction_precision()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    train_paths = list(args.train_data)
    replay_paths = list(args.replay_data)
    broad_replay_paths = list(args.broad_replay)
    all_train_paths = train_paths + replay_paths + broad_replay_paths
    train_conversations = []
    for path in train_paths:
        train_conversations.extend(load_conversations(
            path,
            'grounded',
            (
                args.train_jsonl_limit
                if Path(path).suffix == '.jsonl'
                else None
            ),
        ))
    for path in replay_paths:
        train_conversations.extend(load_conversations(path, 'replay'))
    for path in broad_replay_paths:
        train_conversations.extend(load_conversations(
            path,
            'broad_replay',
            args.broad_replay_limit,
        ))
    dev_conversations = load_conversations(args.dev_data)
    dev_questions = {
        normalized_answer(message['content'])
        for conversation in dev_conversations
        for message in conversation['messages']
        if message.get('role') == 'user'
    }
    before_overlap = len(train_conversations)
    train_conversations = [
        conversation
        for conversation in train_conversations
        if not any(
            normalized_answer(message['content']) in dev_questions
            for message in conversation['messages']
            if message.get('role') == 'user'
        )
    ]
    excluded_dev_overlap = before_overlap - len(train_conversations)
    tokenizer = AutoTokenizer.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
    )
    train_samples, skipped = build_samples(
        train_conversations,
        tokenizer,
        args.max_length,
        target_scope=args.target_scope,
    )
    if len(train_samples) < args.min_training_targets:
        raise ValueError('Too few training targets')
    dev_prompts = build_final_prompts(
        dev_conversations,
        tokenizer,
        args.dev_limit,
    )
    if not dev_prompts:
        raise ValueError('No development prompts were selected')
    layer_indices = sorted(set(args.layer_indices))
    if not layer_indices:
        raise ValueError('At least one decoder layer is required')
    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float16,
        attn_implementation='sdpa',
    ).to('cuda').eval()
    model.requires_grad_(False)
    if args.baseline_result is None:
        base_eval = evaluate(
            model,
            tokenizer,
            dev_prompts,
            'cuda',
            args.max_new_tokens,
        )
    else:
        baseline_payload = json.loads(
            Path(args.baseline_result).read_text(encoding='utf-8')
        )
        base_eval = baseline_payload.get('base_dev')
        if (
            not isinstance(base_eval, dict)
            or [row.get('id') for row in base_eval.get('rows', [])]
            != [row['id'] for row in dev_prompts]
        ):
            raise ValueError('Baseline development prompts do not match')
    layer_adapters = {}
    if not args.no_layer_residual:
        for index in layer_indices:
            if not 0 <= index < len(model.model.layers):
                raise ValueError('Decoder layer index is out of range')
            adapter = ZeroInitLowRankLayerResidual(
                model.model.layers[index],
                args.rank,
                parameter_dtype=torch.float32,
            )
            model.model.layers[index] = adapter
            layer_adapters[index] = adapter
    projection_adapters = {}
    for index in layer_indices:
        if not 0 <= index < len(model.model.layers):
            raise ValueError('Decoder layer index is out of range')
        layer = (
            layer_adapters[index].base
            if index in layer_adapters
            else model.model.layers[index]
        )
        for target in args.projection_targets:
            parent, name = resolve_module(layer, target)
            module = getattr(parent, name)
            if not isinstance(module, torch.nn.Linear):
                raise ValueError('Projection adapter target is not linear')
            adapter = ZeroInitLowRankLinear(
                module,
                args.rank,
                parameter_dtype=torch.float32,
            )
            setattr(parent, name, adapter)
            projection_adapters[
                f'model.layers.{index}.{target}'
            ] = adapter
    output_head = None
    if args.include_output_head:
        output_head = ZeroInitLowRankLinear(
            model.lm_head,
            args.rank,
            parameter_dtype=torch.float32,
        )
        model.lm_head = output_head
    adapters = [
        *layer_adapters.values(),
        *projection_adapters.values(),
    ]
    if output_head is not None:
        adapters.append(output_head)
    if not adapters:
        raise ValueError('At least one adapter must be trainable')
    initialized_projections = []
    if args.init_adapter is not None:
        initialized_projections = initialize_projection_adapters(
            projection_adapters,
            args.init_adapter,
            file_sha(BASE / 'model.safetensors'),
            args.init_scale,
        )
    for adapter in adapters:
        adapter.train()
    parameters = adapter_parameters(adapters)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    probe_samples = []
    for group in ('grounded', 'replay', 'broad_replay'):
        pool = [
            sample
            for sample in train_samples
            if sample['source_group'] == group
        ]
        count = min(8, len(pool))
        probe_samples.extend(
            pool[round(index * (len(pool) - 1) / max(1, count - 1))]
            for index in range(count)
        )
    before = [
        float(target_loss(model, sample, 'cuda').detach())
        for sample in probe_samples
    ]
    pools = {
        group: [
            sample
            for sample in train_samples
            if sample['source_group'] == group
        ]
        for group in ('grounded', 'replay', 'broad_replay')
    }
    optimization_pool = pools['grounded']
    replay_pool = pools['replay'] + pools['broad_replay']
    if not optimization_pool:
        raise ValueError('No primary training targets are available')
    generator = random.Random(args.seed)
    trace = []
    for step in range(args.steps):
        use_replay = (
            replay_pool
            and generator.random() < args.replay_ratio
        )
        pool = replay_pool if use_replay else optimization_pool
        sample = pool[generator.randrange(len(pool))]
        positive_loss = target_loss(model, sample, 'cuda')
        negative_loss = None
        if args.contrastive_weight:
            negative_loss = negative_target_loss(
                model,
                tokenizer,
                sample,
                'cuda',
                args.negative_answer,
            )
            loss = positive_loss - args.contrastive_weight * negative_loss
        else:
            loss = positive_loss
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
            'source_group': sample['source_group'],
            'loss': float(loss.detach()),
            'positive_loss': float(positive_loss.detach()),
            'negative_loss': (
                None
                if negative_loss is None
                else float(negative_loss.detach())
            ),
            'grad': grad,
        })
        if (step + 1) % 10 == 0:
            print(trace[-1], flush=True)
    for adapter in adapters:
        adapter.eval()
    after = [
        float(target_loss(model, sample, 'cuda').detach())
        for sample in probe_samples
    ]
    candidate_eval = evaluate(
        model,
        tokenizer,
        dev_prompts,
        'cuda',
        args.max_new_tokens,
    )
    checkpoint = output / 'adapter.pt'
    base_sha = file_sha(BASE / 'model.safetensors')
    torch.save({
        'format': FORMAT_V3 if projection_adapters else FORMAT_V2,
        'rank': args.rank,
        'layer_indices': layer_indices,
        'layer_states': {
            str(index): {
                'down': adapter.down.detach().cpu(),
                'up': adapter.up.detach().cpu(),
            }
            for index, adapter in layer_adapters.items()
        },
        'projection_states': {
            path: {
                'down': adapter.down.detach().cpu(),
                'up': adapter.up.detach().cpu(),
            }
            for path, adapter in projection_adapters.items()
        },
        'output_head_state': (
            None
            if output_head is None
            else {
                'down': output_head.down.detach().cpu(),
                'up': output_head.up.detach().cpu(),
            }
        ),
        'base_sha256': base_sha,
        'prompt': PROMPT,
    }, checkpoint)
    result = {
        'format': 'spora-deepseek-grounded-adapter-result-v1',
        'steps': args.steps,
        'rank': args.rank,
        'layer_indices': layer_indices,
        'no_layer_residual': args.no_layer_residual,
        'projection_targets': list(args.projection_targets),
        'projection_adapters': sorted(projection_adapters),
        'include_output_head': args.include_output_head,
        'lr': args.lr,
        'seed': args.seed,
        'replay_ratio': args.replay_ratio,
        'target_scope': args.target_scope,
        'contrastive_weight': args.contrastive_weight,
        'negative_answer': args.negative_answer,
        'init_adapter': (
            None
            if args.init_adapter is None
            else str(args.init_adapter)
        ),
        'init_adapter_sha256': (
            None
            if args.init_adapter is None
            else file_sha(args.init_adapter)
        ),
        'init_scale': (
            None
            if args.init_adapter is None
            else args.init_scale
        ),
        'initialized_projections': initialized_projections,
        'train_sources': [str(path) for path in all_train_paths],
        'train_source_sha256': {
            str(path): file_sha(path)
            for path in all_train_paths
        },
        'dev_source': str(args.dev_data),
        'dev_source_sha256': file_sha(args.dev_data),
        'train_targets': len(train_samples),
        'train_target_sources': dict(Counter(
            sample['source_group']
            for sample in train_samples
        )),
        'train_target_categories': dict(Counter(
            sample['category']
            for sample in train_samples
        )),
        'skipped_long_targets': skipped,
        'excluded_dev_overlap_conversations': excluded_dev_overlap,
        'probe_examples': len(probe_samples),
        'before_loss': sum(before) / len(before),
        'after_loss': sum(after) / len(after),
        'trace': trace,
        'base_dev': base_eval,
        'candidate_dev': candidate_eval,
        'adapter_sha256': file_sha(checkpoint),
        'base_sha256': base_sha,
        'seconds': time.perf_counter() - started,
        'limitations': [
            'Automatic answer containment and repetition checks are not semantic approval.',
            'The development split is project-authored and does not prove general chat.',
            'A candidate must also preserve older SPORA routes before becoming the default.',
        ],
    }
    (output / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )
    print(json.dumps({
        'complete': True,
        'before_loss': result['before_loss'],
        'after_loss': result['after_loss'],
        'base_dev': base_eval['summary'],
        'candidate_dev': candidate_eval['summary'],
        'seconds': result['seconds'],
    }, ensure_ascii=False))


def parse_layers(value):
    try:
        layers = [int(part) for part in value.split(',') if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Layer indices must be integers') from exc
    if not layers or any(index < 0 for index in layers):
        raise argparse.ArgumentTypeError('Layer indices must be nonnegative')
    return layers


def parse_targets(value):
    targets = [
        part.strip()
        for part in value.split(',')
        if part.strip()
    ]
    if not targets or any(target.startswith('.') or target.endswith('.') for target in targets):
        raise argparse.ArgumentTypeError('Projection targets are invalid')
    return targets


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--train-data',
        type=Path,
        action='append',
        default=None,
    )
    parser.add_argument(
        '--replay-data',
        type=Path,
        action='append',
        default=None,
    )
    parser.add_argument('--no-default-replay', action='store_true')
    parser.add_argument(
        '--broad-replay',
        type=Path,
        action='append',
        default=[],
    )
    parser.add_argument('--broad-replay-limit', type=int, default=128)
    parser.add_argument(
        '--target-scope',
        choices=('all', 'final'),
        default='all',
    )
    parser.add_argument('--train-jsonl-limit', type=int, default=128)
    parser.add_argument('--replay-ratio', type=float, default=0.35)
    parser.add_argument('--dev-data', type=Path, default=DEFAULT_DEV)
    parser.add_argument('--baseline-result', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=160)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=71392)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--dev-limit', type=int, default=30)
    parser.add_argument('--min-training-targets', type=int, default=32)
    parser.add_argument('--contrastive-weight', type=float, default=0.0)
    parser.add_argument('--negative-answer', default=NEGATIVE_ANSWER)
    parser.add_argument('--init-adapter', type=Path)
    parser.add_argument('--init-scale', type=float, default=1.0)
    parser.add_argument('--layer-indices', type=parse_layers, default=[22, 24, 27])
    parser.add_argument('--no-layer-residual', action='store_true')
    parser.add_argument(
        '--projection-targets',
        type=parse_targets,
        default=[],
    )
    parser.add_argument('--include-output-head', action='store_true')
    args = parser.parse_args()
    if args.train_data is None:
        args.train_data = list(DEFAULT_TRAIN)
    if args.replay_data is None:
        args.replay_data = (
            [] if args.no_default_replay else list(DEFAULT_REPLAY)
        )
    if (
        args.steps < 1
        or args.rank < 1
        or not 0 < args.lr <= 0.1
        or args.weight_decay < 0
        or not 0 <= args.replay_ratio <= 1
        or args.broad_replay_limit < 1
        or args.train_jsonl_limit < 1
        or args.max_length < 64
        or args.max_new_tokens < 1
        or args.dev_limit < 1
        or args.min_training_targets < 1
        or not 0 <= args.contrastive_weight <= 4
        or not args.negative_answer.strip()
        or not 0 < args.init_scale <= 4
    ):
        parser.error('Training or evaluation settings are invalid')
    run(args)
