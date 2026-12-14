"""Train a zero-init SPORA residual inside a Qwen-compatible FFN projection."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_original_all_control_20261121 import evaluate
from audit_awake_multiturn_layers import ceval_questions
from deepseek_output_aligned_memory import MODEL, sha, torch, write
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated
from spora.language_training import atomic_save
from spora.research_lowrank_residual import ZeroInitLowRankLinear
from train_awake_dialogue_recovery import dialogue_cases, memory_logits
from train_awake_feedforward_replay import paired_targets
from train_awake_native_outputs import cache_language_targets, divergence, memory_batches
from train_awake_replacement_replay import answer_logits


SOURCE = Path('runs/qwen-compatible-feedforward-memory-v1/integrated.pt')
SEED = 92127


def position_limit(decoder):
    limits = [getattr(layer, 'max_length', decoder.base.config.max_position_embeddings)
              for layer in decoder.base.model.layers
              if hasattr(layer, 'max_length')]
    return min(limits, default=decoder.base.config.max_position_embeddings)


def train(decoder, tokenizer, organism, adapter, steps, reference_weight, memory_weight):
    language = cache_language_targets(decoder, dialogue_cases(tokenizer)[::2])
    memory = paired_targets(decoder, tokenizer, organism)
    batches = memory_batches(memory, contrast_weight=.5)
    if not language or not batches:
        raise ValueError('Training curriculum is empty')
    parameters = [adapter.down, adapter.up]
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, weight_decay=0.)
    order = list(range(len(language)))
    random.Random(SEED).shuffle(order)
    losses = []
    for step in range(steps):
        prompt, tail, teacher = language[order[step % len(order)]]
        logits = answer_logits(decoder, prompt, tail)
        language_loss = divergence(logits, teacher)
        reference_loss = torch.nn.functional.cross_entropy(logits, torch.tensor(tail, device=logits.device))
        loss = language_loss + reference_weight * reference_loss
        memory_value = 0.
        contrast_value = 0.
        if step % 3 == 0:
            batch = batches[(step // 3) % len(batches)]
            terms = []
            for (memory_prompt, memory_tail, kwargs, memory_teacher), contrast in batch:
                actual = memory_logits(decoder, memory_prompt, memory_tail, kwargs)
                memory_loss = divergence(actual, memory_teacher)
                value_loss = torch.nn.functional.cross_entropy(
                    actual, torch.tensor(memory_tail, device=actual.device))
                contrast_loss = actual.new_zeros(())
                if contrast is not None:
                    position, expected, alternative = contrast
                    contrast_loss = torch.nn.functional.softplus(
                        1. - (actual[position, expected] - actual[position, alternative]))
                terms.append(memory_loss + .25 * value_loss + .5 * contrast_loss)
                memory_value += float(memory_loss.detach()) / len(batch)
                contrast_value += float(contrast_loss.detach()) / len(batch)
            loss = loss + memory_weight * sum(terms) / len(terms)
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite training loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append({'language_kl': float(language_loss.detach()),
                       'reference_ce': float(reference_loss.detach()),
                       'memory_kl': memory_value, 'memory_contrast': contrast_value,
                       'residual_norm': adapter.residual_norm()})
        if (step + 1) % 24 == 0:
            window = losses[-24:]
            print('Step', step + 1, {key: round(sum(row[key] for row in window) / len(window), 6)
                                     for key in window[0]}, flush=True)
    adapter.requires_grad_(False).eval()
    return losses, len(language), len(batches)


def main(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.manual_seed(SEED)
    base = load_full_streamed()
    decoder, organism, state = load_integrated(SOURCE, base, MODEL)
    decoder.eval().requires_grad_(False)
    layer = decoder.base.model.layers[args.layer]
    source_ffn = layer.layer.mlp
    if not hasattr(source_ffn, 'down') or hasattr(source_ffn.down, 'base'):
        raise ValueError('Expected an unadapted compatible SPORA feed-forward projection')
    limit = position_limit(decoder)
    tokenizer = __import__('transformers').AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False)
    baseline = evaluate(decoder, tokenizer, organism, args.ceval, limit)
    adapter = ZeroInitLowRankLinear(source_ffn.down, args.rank, parameter_dtype=torch.float32)
    source_ffn.down = adapter
    with torch.no_grad():
        probe = torch.randn(1, 3, adapter.base.in_features, device='cuda', dtype=adapter.base.weight.dtype)
        if not torch.equal(adapter.base(probe), adapter(probe)):
            raise ValueError('Zero initialized residual changed the initial projection')
    losses, language_count, batch_count = train(
        decoder, tokenizer, organism, adapter, args.steps, args.reference_weight, args.memory_weight)
    adapted = evaluate(decoder, tokenizer, organism, args.ceval, limit)
    adapter_path = args.output / f'layer-{args.layer}-ffn-down-residual.pt'
    atomic_save({
        'format': 'spora-qwen-compatible-ffn-down-lowrank-residual-v1',
        'source_checkpoint': str(SOURCE), 'layer': args.layer, 'rank': args.rank,
        'state': {'down': adapter.down.detach().cpu(), 'up': adapter.up.detach().cpu()},
    }, adapter_path)
    write(args.output / 'result.json', {
        'format': 'spora-qwen-compatible-ffn-down-lowrank-residual-diagnostic-v1',
        'source_checkpoint': str(SOURCE), 'layer': args.layer, 'rank': args.rank,
        'steps': args.steps, 'reference_weight': args.reference_weight,
        'memory_weight': args.memory_weight, 'before': baseline, 'after': adapted,
        'losses': losses, 'language_sequences': language_count,
        'memory_batches': batch_count, 'adapter_sha256': sha(adapter_path),
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })
    print('Before', baseline['summary'], flush=True)
    print('After', adapted['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layer', type=int, default=5)
    parser.add_argument('--steps', type=int, default=96)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--reference-weight', type=float, default=.25)
    parser.add_argument('--memory-weight', type=float, default=.5)
    args = parser.parse_args()
    if args.steps < 1 or args.rank < 1 or args.reference_weight < 0 or args.memory_weight < 0:
        parser.error('Steps and rank must be positive and loss weights must be nonnegative')
    if not args.ceval.is_dir():
        parser.error('C-Eval directory does not exist')
    main(args)
