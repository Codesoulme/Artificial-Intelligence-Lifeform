"""Train a function-preserving SPORA residual on the reviewed Chinese curriculum."""

import argparse
import json
import random
import time
from pathlib import Path

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_multiturn_layers import CEVAL_SUBJECTS, ceval_questions
from audit_awake_native_block import evaluate_with_value_switches
from deepseek_output_aligned_memory import MODEL, ROOT, SOURCE, read, sha, torch, write
from spora.language_training import atomic_save
from spora.research_lowrank_residual import ZeroInitLowRankLinear
from train_awake_original_natural_dialogue_residual_20261121 import (
    REASONING_TEXTS,
    attach_adapters,
    cache_teacher,
    prose_cases,
)
from train_awake_feedforward_replay import paired_targets
from train_awake_replacement_replay import answer_logits, divergence, load_layer_pair, switch


CURRICULUM = ROOT / 'runs/teaching-curriculum-v5'
LAYERS = (9, 15, 21, 27)
SEED = 20261121
LIMIT = 512


def reviewed_cases(tokenizer):
    """Convert reviewed message paths into next-answer targets.

    The prompt keeps the complete preceding conversation. DeepSeek's empty
    reasoning segment is made explicit so the adapter learns the same output
    contract used by the runtime diagnostics.
    """
    rows = []
    suffix = tokenizer.encode('</think>\n\n', add_special_tokens=False)
    seen = set()
    for name in ('teacher.jsonl', 'foundations.jsonl'):
        with (CURRICULUM / name).open(encoding='utf-8') as stream:
            for line in stream:
                record = json.loads(line)
                messages = record.get('messages')
                if not isinstance(messages, list):
                    raise ValueError(f'Invalid messages in {name}')
                history = []
                for message in messages:
                    if message.get('role') == 'assistant':
                        if not history or history[-1].get('role') != 'user':
                            raise ValueError(f'Unexpected assistant boundary in {name}')
                        rendered = tokenizer.apply_chat_template(
                            history, tokenize=False, add_generation_prompt=True)
                        prompt = tokenizer.encode(rendered, add_special_tokens=False)
                        target = tokenizer.encode(
                            REASONING_TEXTS[len(rows) % len(REASONING_TEXTS)],
                            add_special_tokens=False)
                        target += suffix
                        target += tokenizer.encode(message['content'], add_special_tokens=False)
                        target.append(tokenizer.eos_token_id)
                        if len(prompt) + len(target) <= LIMIT:
                            key = (tuple(prompt), tuple(target))
                            if key not in seen:
                                rows.append((message['content'], prompt, target))
                                seen.add(key)
                    history.append(message)
    if len(rows) < 80:
        raise ValueError(f'Reviewed curriculum unexpectedly small: {len(rows)}')
    return rows


def train(decoder, adapters, language, prose, memory, steps, learning_rate, teacher_weight,
          prose_weight, train_layers, residual_penalty):
    for index, group in adapters.items():
        for module in group.values():
            module.base.requires_grad_(False)
            module.down.requires_grad_(index in train_layers)
            module.up.requires_grad_(index in train_layers)
    parameters = [parameter for index, group in adapters.items() if index in train_layers
                  for module in group.values() for parameter in (module.down, module.up)]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.)
    rng = random.Random(SEED)
    losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        if memory and step % 5 == 0:
            prompt, target, controls, teacher = memory[(step // 5) % len(memory)]
            logits = decoder(input_ids=torch.tensor([prompt + target[:-1]], device='cuda'),
                             logits_to_keep=len(target), **controls).logits[0].float()
            loss = .25 * divergence(logits, teacher) + .75 * torch.nn.functional.cross_entropy(
                logits, torch.tensor(target, device='cuda'))
            source = 'memory'
        elif step % 4 == 1 and prose:
            prompt, target, teacher = prose[rng.randrange(len(prose))]
            logits = answer_logits(decoder, prompt, target)
            loss = prose_weight * divergence(logits, teacher)
            source = 'prose_preservation'
        else:
            prompt, target, teacher = language[rng.randrange(len(language))]
            logits = answer_logits(decoder, prompt, target)
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(target, device='cuda'))
            loss = loss + teacher_weight * divergence(logits, teacher)
            source = 'reviewed_dialogue'
        if residual_penalty:
            loss = loss + residual_penalty * sum(
                module.up.float().square().mean() + module.down.float().square().mean()
                for index, group in adapters.items() if index in train_layers
                for module in group.values())
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append({'step': step + 1, 'source': source, 'loss': float(loss.detach())})
        if step == 0 or (step + 1) % 32 == 0 or step + 1 == steps:
            window = losses[-32:]
            print('Step', step + 1, 'loss', round(sum(row['loss'] for row in window) / len(window), 5), flush=True)
    for group in adapters.values():
        for module in group.values():
            module.requires_grad_(False).eval()
    return losses


def main(output, ceval, steps, learning_rate, teacher_weight, prose_weight,
         train_layers, residual_penalty):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    sources = (SOURCE, MODEL / 'model.safetensors', MODEL / 'tokenizer.json',
               MODEL / 'tokenizer_config.json', CURRICULUM / 'teacher.jsonl',
               CURRICULUM / 'foundations.jsonl', ROOT / 'data/chinese-foundations.json', script,
               *(ceval / f'{subject}.parquet' for subject in CEVAL_SUBJECTS))
    protected = {path: sha(path) for path in sources}
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    switch(decoder, originals)
    questions = list(ceval_questions(ceval, tokenizer))
    _, held_memory = history_cases(organism)
    changed = [(key, name, (earlier + 2) % 8, (current + 2) % 8)
               for key, name, earlier, current in HISTORY]
    _, alternate_memory = history_cases(organism, changed)
    reviewed = reviewed_cases(tokenizer)
    prose = [(prompt, target, teacher) for prompt, target, teacher in cache_teacher(
        decoder, [(None, prompt, target) for prompt, target in prose_cases(tokenizer)])]
    replay = paired_targets(decoder, tokenizer, organism)
    teacher = cache_teacher(decoder, reviewed)
    language = [(prompt, target, teacher_row)
                for (_, prompt, target), (_, _, teacher_row) in zip(reviewed, teacher, strict=True)]
    if not language or not replay:
        raise ValueError('Reviewed dialogue or memory replay is empty')
    zero = evaluate_with_value_switches(decoder, tokenizer, held_memory, alternate_memory,
                                        questions, decoder.base.config.max_position_embeddings)
    adapters = attach_adapters(decoder)
    if evaluate_with_value_switches(decoder, tokenizer, held_memory, alternate_memory,
                                    questions, decoder.base.config.max_position_embeddings) != zero:
        raise ValueError('Zero initialized adapters changed the control behavior')
    losses = train(decoder, adapters, language, prose, replay, steps, learning_rate,
                   teacher_weight, prose_weight, train_layers, residual_penalty)
    trained = evaluate_with_value_switches(decoder, tokenizer, held_memory, alternate_memory,
                                           questions, decoder.base.config.max_position_embeddings)
    adapter_hashes = {}
    for index, group in adapters.items():
        path = output / f'layer-{index}-residuals.pt'
        atomic_save({
            'format': 'spora-original-reviewed-dialogue-residual-v1',
            'layer': index,
            'rank': 8,
            'source_sha256': protected[SOURCE],
            'base_sha256': protected[MODEL / 'model.safetensors'],
            'state': {name: {'down': module.down.detach().cpu(), 'up': module.up.detach().cpu()}
                      for name, module in group.items()},
        }, path)
        adapter_hashes[str(index)] = sha(path)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during training')
    write(output / 'result.json', {
        'format': 'spora-original-reviewed-dialogue-residual-diagnostic-v1',
        'layers': LAYERS,
        'rank': 8,
        'steps': steps,
        'learning_rate': learning_rate,
        'teacher_weight': teacher_weight,
        'prose_weight': prose_weight,
        'train_layers': sorted(train_layers),
        'residual_penalty': residual_penalty,
        'reviewed_sequences': len(reviewed),
        'reviewed_target_tokens': sum(len(row[2]) for row in reviewed),
        'prose_sequences': len(prose),
        'memory_sequences': len(replay),
        'zero_initialized': zero['summary'],
        'trained': trained['summary'],
        'losses': losses,
        'adapter_sha256': adapter_hashes,
        'sources': {str(path): digest for path, digest in protected.items()},
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })
    print('Zero initialized', zero['summary'], flush=True)
    print('Trained', trained['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=512)
    parser.add_argument('--learning-rate', type=float, default=5e-5)
    parser.add_argument('--teacher-weight', type=float, default=.05)
    parser.add_argument('--prose-weight', type=float, default=.1)
    parser.add_argument('--train-layers', type=int, nargs='+', default=list(LAYERS))
    parser.add_argument('--residual-penalty', type=float, default=0.)
    args = parser.parse_args()
    if (args.steps < 1 or args.learning_rate <= 0 or args.teacher_weight < 0 or args.prose_weight < 0
            or args.residual_penalty < 0 or not set(args.train_layers).issubset(LAYERS)):
        parser.error('Expected positive steps, learning rate, and nonnegative weights')
    if not args.ceval.is_dir() or not CURRICULUM.is_dir():
        parser.error('Expected existing data directories')
    main(args.output, args.ceval, args.steps, args.learning_rate, args.teacher_weight,
         args.prose_weight, set(args.train_layers), args.residual_penalty)
