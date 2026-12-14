"""Train a zero initialized SPORA residual beside an original attention output."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_feedforward_memory import history_cases
from audit_awake_language_layers import load_layer_pair
from audit_awake_multiturn_layers import ceval_questions
from audit_awake_original_all_control_20261121 import evaluate
from deepseek_output_aligned_memory import MODEL, SOURCE, sha, torch, write
from spora.language_training import atomic_save
from spora.research_lowrank_residual import ZeroInitLowRankLinear
from train_awake_dialogue_recovery import dialogue_cases, memory_logits
from train_awake_native_outputs import cache_language_targets, divergence, memory_batches
from train_awake_replacement_replay import answer_logits, switch


SEED = 92111
LAYER = 9


def train(decoder, tokenizer, organism, adapter, steps, reference_weight, memory_weight):
    from train_awake_feedforward_replay import paired_targets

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
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append({
            'language_kl': float(language_loss.detach()),
            'reference_ce': float(reference_loss.detach()),
            'memory_kl': memory_value,
            'memory_contrast': contrast_value,
            'residual_norm': adapter.residual_norm(),
        })
        if (step + 1) % 24 == 0:
            window = losses[-24:]
            print('Step', step + 1, {key: sum(row[key] for row in window) / len(window)
                                     for key in window[0]}, flush=True)
    adapter.requires_grad_(False).eval()
    return losses, len(language), len(batches)


def main(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    protected = {
        SOURCE: sha(SOURCE),
        MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors'),
        MODEL / 'tokenizer.json': sha(MODEL / 'tokenizer.json'),
        MODEL / 'tokenizer_config.json': sha(MODEL / 'tokenizer_config.json'),
        **{args.ceval / f'{subject}.parquet': sha(args.ceval / f'{subject}.parquet')
           for subject in ('high_school_chinese', 'logic', 'middle_school_mathematics')},
    }
    started = time.perf_counter()
    torch.manual_seed(SEED)
    decoder, tokenizer, originals, replacements, organism, _ = load_layer_pair()
    switch(decoder, originals)
    layer = decoder.base.model.layers[LAYER]
    if hasattr(layer.self_attn.o_proj, 'base'):
        raise ValueError('Layer 9 already has an output residual')
    baseline = evaluate(decoder, tokenizer, organism, args.ceval, decoder.base.config.max_position_embeddings)
    original_output = layer.self_attn.o_proj
    adapter = ZeroInitLowRankLinear(original_output, args.rank, parameter_dtype=torch.float32)
    layer.self_attn.o_proj = adapter
    with torch.no_grad():
        probe = torch.randn(1, 3, adapter.base.in_features, device='cuda', dtype=adapter.base.weight.dtype)
        if not torch.equal(adapter.base(probe), adapter(probe)):
            raise ValueError('Zero initialized residual changed the initial projection')
    losses, language_count, memory_count = train(
        decoder, tokenizer, organism, adapter, args.steps, args.reference_weight, args.memory_weight)
    adapted = evaluate(decoder, tokenizer, organism, args.ceval, decoder.base.config.max_position_embeddings)
    adapter_path = args.output / 'layer-9-attention-output-residual.pt'
    atomic_save({
        'format': 'spora-original-attention-output-lowrank-residual-v1',
        'layer': LAYER,
        'rank': args.rank,
        'source_sha256': protected[SOURCE],
        'base_sha256': protected[MODEL / 'model.safetensors'],
        'state': {'down': adapter.down.detach().cpu(), 'up': adapter.up.detach().cpu()},
    }, adapter_path)
    layer.self_attn.o_proj = original_output
    switch(decoder, replacements)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during the experiment')
    write(args.output / 'result.json', {
        'format': 'spora-original-attention-output-lowrank-residual-diagnostic-v1',
        'layer': LAYER,
        'rank': args.rank,
        'steps': args.steps,
        'reference_weight': args.reference_weight,
        'memory_weight': args.memory_weight,
        'before': baseline,
        'after': adapted,
        'losses': losses,
        'language_sequences': language_count,
        'memory_batches': memory_count,
        'adapter_sha256': sha(adapter_path),
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'sources': {str(path): digest for path, digest in protected.items()},
    })
    print('Before', baseline['summary'], flush=True)
    print('After', adapted['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=96)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--reference-weight', type=float, default=.25)
    parser.add_argument('--memory-weight', type=float, default=.5)
    args = parser.parse_args()
    if args.steps < 1 or args.rank < 1 or args.reference_weight < 0 or args.memory_weight < 0:
        parser.error('Steps and rank must be positive and weights must be nonnegative')
    main(args)
