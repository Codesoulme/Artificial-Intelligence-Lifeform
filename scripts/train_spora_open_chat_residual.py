"""Continue the ordinary-chat residuals with held-out behavior lessons."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

import torch
from torch.nn import functional as F

from scripts.audit_spora_layer24_opening_window import (
    MODEL, AutoTokenizer, frozen_digest, load_full_streamed,
    load_integrated_runtime, store_json, torch,
)
from spora.language_training import atomic_save
from spora.pretrained_attention import SPORAResidualBlock, without_dialogue_residuals


SEED = 29117
LAYERS = (22, 24, 27)


def digest(path):
    result = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def encode_pair(tokenizer, messages):
    if (not messages or messages[-1]['role'] != 'assistant'
            or any(message['role'] != ('assistant' if index % 2 else 'user')
                   for index, message in enumerate(messages))):
        raise ValueError('Expected alternating user and assistant messages')
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True,
    )
    if not prompt.endswith('<think>\n'):
        raise ValueError('Unexpected DeepSeek prompt template')
    prompt += '</think>\n\n'
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    target_ids = (
        tokenizer.encode(messages[-1]['content'], add_special_tokens=False)
        + [tokenizer.eos_token_id]
    )
    if not target_ids or len(prompt_ids) + len(target_ids) > 384:
        raise ValueError('Training pair exceeds the residual context budget')
    return prompt_ids, target_ids


def behavior_rows(paths, tokenizer):
    rows = []
    for path in paths:
        payload = json.loads(path.read_text(encoding='utf-8'))
        for example in payload['examples']:
            prompt, target = encode_pair(tokenizer, example['messages'])
            rejected_target = None
            if example.get('rejected_answer'):
                rejected_prompt, rejected_target = encode_pair(tokenizer, [
                    *example['messages'][:-1],
                    {'role': 'assistant', 'content': example['rejected_answer']},
                ])
                if rejected_prompt != prompt:
                    raise ValueError('Rejected answer uses a different prompt')
            rows.append({
                'category': example['category'],
                'prompt': prompt,
                'target': target,
                'rejected_target': rejected_target,
            })
    if not rows:
        raise ValueError('Behavior training set is empty')
    return rows


def replay_rows(path, tokenizer, limit):
    payload = json.loads(path.read_text(encoding='utf-8'))
    rows = []
    for dialogue in payload['training']:
        messages = []
        for turn in dialogue:
            if len(turn) != 2:
                raise ValueError('Replay dialogue must contain user/assistant pairs')
            messages.extend([
                {'role': 'user', 'content': turn[0]},
                {'role': 'assistant', 'content': turn[1]},
            ])
            prompt, target = encode_pair(tokenizer, messages)
            rows.append({'category': 'replay', 'prompt': prompt, 'target': target})
    if not rows:
        raise ValueError('Replay set is empty')
    random.Random(SEED).shuffle(rows)
    return rows[:limit]


def logits_for(decoder, prompt, target):
    ids = torch.tensor([prompt + target[:-1]], device='cuda')
    return decoder(
        input_ids=ids, use_cache=False, logits_to_keep=len(target),
    ).logits[0].float()


@torch.no_grad()
def teacher_logits(decoder, prompt, target):
    with without_dialogue_residuals():
        return logits_for(decoder, prompt, target).log_softmax(-1)


def preserve_parameters(parameters):
    return [parameter.detach().clone() for parameter in parameters]


def main(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    sources = {
        path: digest(path) for path in (
            args.checkpoint, args.behavior_data, *args.extra_behavior_data, args.replay_data,
            MODEL / 'config.json', MODEL / 'model.safetensors',
            MODEL / 'tokenizer.json', MODEL / 'tokenizer_config.json',
            Path(__file__),
        )
    }
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    behavior = behavior_rows(
        [args.behavior_data, *args.extra_behavior_data],
        tokenizer,
    )
    if args.categories:
        allowed = set(args.categories)
        behavior = [row for row in behavior if row['category'] in allowed]
        if not behavior:
            raise ValueError('No behavior rows remain after category filtering')
    replay = replay_rows(args.replay_data, tokenizer, args.replay_rows)
    base = load_full_streamed(stage_output_projection=True)
    runtime = load_integrated_runtime(args.checkpoint, base, MODEL, disposable_base=True)
    decoder = runtime.decoder.eval().requires_grad_(False)
    identity = frozen_digest(runtime.organism, runtime.state)
    blocks = {}
    for index in LAYERS:
        container = decoder.base.model.layers[index]
        block = container.layer if container.__class__.__name__ == '_MemoryDecoderLayer' else container
        if not isinstance(block, SPORAResidualBlock):
            raise ValueError(f'Layer {index} is not an ordinary residual block')
        blocks[index] = block
    decoder.base.lm_head.to(decoder.base.device)
    parameters = []
    for block in blocks.values():
        block.base.requires_grad_(False)
        block.down.weight.requires_grad_(True)
        block.up.weight.requires_grad_(True)
        parameters.extend((block.down.weight, block.up.weight))
    initial = preserve_parameters(parameters)
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.)
    rng = random.Random(SEED)
    trace = []

    def train_row(row):
        teacher = teacher_logits(decoder, row['prompt'], row['target'])
        logits = logits_for(decoder, row['prompt'], row['target'])
        labels = torch.tensor(row['target'], device='cuda')
        ce = F.cross_entropy(logits, labels)
        retention = F.kl_div(
            logits.log_softmax(-1), teacher, log_target=True, reduction='batchmean',
        )
        preference = logits.new_zeros(())
        if row.get('rejected_target') is not None:
            rejected_logits = logits_for(
                decoder,
                row['prompt'],
                row['rejected_target'],
            )
            rejected_nll = F.cross_entropy(
                rejected_logits,
                torch.tensor(row['rejected_target'], device='cuda'),
            )
            preference = F.relu(args.preference_margin + ce - rejected_nll)
        weight = {
            'identity': 3.,
            'time': 2.,
            'list': 2.,
            'format': 1.5,
            'conversation': 1.,
            'adverse_plan': 3.,
            'unknown': 3.,
            'arithmetic': 2.,
            'plan': 2.,
            'role': 2.,
            'item': 2.,
            'style': 3.,
            'explain': 1.5,
            'ambiguity': 2.,
            'paraphrase': 1.5,
            'order': 2.,
            'absence': 3.,
            'replay': 1.,
        }[row['category']]
        loss = (
            weight * ce
            + args.retention_weight * retention
            + args.preference_weight * preference
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        return {
            'category': row['category'],
            'ce': float(ce.detach()),
            'retention_kl': float(retention.detach()),
            'preference': float(preference.detach()),
            'loss': float(loss.detach()),
            'residual_norm': sum(block.residual_norm() for block in blocks.values()),
        }

    torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps):
        row = replay[step % len(replay)] if step % 4 == 3 else behavior[rng.randrange(len(behavior))]
        item = train_row(row)
        item['step'] = step + 1
        trace.append(item)
        if (step + 1) % 16 == 0:
            window = trace[-16:]
            print({
                'step': step + 1,
                'ce': sum(row['ce'] for row in window) / len(window),
                'kl': sum(row['retention_kl'] for row in window) / len(window),
                'preference': sum(row['preference'] for row in window) / len(window),
                'loss': sum(row['loss'] for row in window) / len(window),
                'residual_norm': window[-1]['residual_norm'],
            }, flush=True)

    residual_delta = {
        name: parameter.detach().cpu() - before.cpu()
        for name, before, parameter in zip(
            [f'layer{index}.{name}' for index, block in blocks.items()
             for name in ('down.weight', 'up.weight')],
            initial,
            parameters,
            strict=True,
        )
    }
    atomic_save(residual_delta, args.output / 'residual-delta.pt')
    checkpoint_path = args.output / 'integrated.pt'
    runtime.save(checkpoint_path)
    if identity != frozen_digest(runtime.organism, runtime.state) or any(
            digest(path) != value for path, value in sources.items()):
        raise ValueError('A protected source or individual changed')
    report = {
        'format': 'spora-open-chat-residual-v1',
        'steps': args.steps,
        'learning_rate': args.learning_rate,
        'retention_weight': args.retention_weight,
        'preference_weight': args.preference_weight,
        'preference_margin': args.preference_margin,
        'behavior_rows': len(behavior),
        'replay_rows': len(replay),
        'layers': list(LAYERS),
        'trace': trace,
        'individual_sha256': identity,
        'sources': {str(path): value for path, value in sources.items()},
        'candidate_sha256': digest(checkpoint_path),
        'seconds': perf_counter() - started,
        'peak_cuda_bytes': torch.cuda.max_memory_allocated(),
    }
    store_json(args.output / 'result.json', report)
    print({
        'candidate': str(checkpoint_path),
        'steps': args.steps,
        'seconds': report['seconds'],
        'peak_gib': report['peak_cuda_bytes'] / 1024 ** 3,
    }, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('behavior_data', type=Path)
    parser.add_argument('replay_data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--extra-behavior-data', type=Path, action='append', default=[])
    parser.add_argument('--categories', nargs='+', choices=(
        'identity', 'time', 'list', 'format', 'conversation', 'adverse_plan',
        'unknown', 'arithmetic', 'plan', 'role', 'item', 'style', 'explain',
        'ambiguity', 'paraphrase', 'order', 'absence',
    ))
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--retention-weight', type=float, default=.25)
    parser.add_argument('--preference-weight', type=float, default=0.)
    parser.add_argument('--preference-margin', type=float, default=.5)
    parser.add_argument('--replay-rows', type=int, default=128)
    args = parser.parse_args()
    if (
        args.steps < 1
        or args.learning_rate <= 0
        or args.retention_weight < 0
        or args.preference_weight < 0
        or args.preference_margin < 0
        or args.replay_rows < 1
    ):
        parser.error('Training settings are invalid')
    main(args)
