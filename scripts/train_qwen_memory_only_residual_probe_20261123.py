"""Train one memory-only residual while leaving the ordinary language path frozen."""

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

from deepseek_output_aligned_memory import MODEL, sha, torch, write
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated_runtime
from spora.language_training import atomic_save
from spora.pretrained_attention import SPORAResidualBlock
from train_awake_dialogue_recovery import memory_logits
from train_awake_feedforward_replay import paired_targets
from train_qwen_compatible_ffn_residual_20261121 import divergence


SOURCE = ROOT / 'runs/qwen-compatible-memory-gated-residual-v1/integrated.pt'
SEED = 20261123


def attach_memory_only(decoder, layer_index, rank):
    if layer_index not in decoder.compatible_block_indices:
        raise ValueError('The selected layer is not a compatible Qwen block')
    if layer_index in decoder.layer_indices:
        raise ValueError('The selected layer already owns a feed-forward memory wrapper')
    layer = decoder.base.model.layers[layer_index]
    if isinstance(layer, SPORAResidualBlock):
        raise ValueError('The selected layer already has a residual')
    block = SPORAResidualBlock(layer, rank=rank, memory_context=decoder._memory_context)
    decoder.base.model.layers[layer_index] = block
    return block


def train(decoder, tokenizer, organism, block, steps, learning_rate):
    rows = paired_targets(decoder, tokenizer, organism)
    if not rows:
        raise ValueError('The memory curriculum is empty')
    optimizer = torch.optim.AdamW((block.down.weight, block.up.weight),
                                  lr=learning_rate, weight_decay=0.)
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    losses = []
    for step in range(steps):
        prompt, tail, controls, teacher = rows[order[step % len(order)]]
        logits = memory_logits(decoder, prompt, tail, controls)
        teacher_loss = divergence(logits, teacher)
        target = torch.tensor(tail, device=logits.device)
        supervised = torch.nn.functional.cross_entropy(logits, target)
        loss = .25 * teacher_loss + supervised
        if not bool(torch.isfinite(loss)):
            raise ValueError('Nonfinite memory-only residual loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_((block.down.weight, block.up.weight), 1.,
                                      error_if_nonfinite=True)
        optimizer.step()
        losses.append({
            'loss': float(loss.detach()),
            'teacher_kl': float(teacher_loss.detach()),
            'supervised_ce': float(supervised.detach()),
            'residual_norm': block.residual_norm(),
        })
        if (step + 1) % 24 == 0:
            window = losses[-24:]
            print('Step', step + 1, {
                key: round(sum(row[key] for row in window) / len(window), 6)
                for key in window[0]
            }, flush=True)
    return rows, losses


def main(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    args.output.mkdir(parents=True, exist_ok=True)
    protected = {
        SOURCE: sha(SOURCE),
        MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors'),
        MODEL / 'tokenizer.json': sha(MODEL / 'tokenizer.json'),
    }
    started = time.perf_counter()
    torch.manual_seed(SEED)
    random.seed(SEED)
    tokenizer = __import__('transformers').AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False)
    runtime = load_integrated_runtime(SOURCE, load_full_streamed(), MODEL)
    decoder, organism = runtime.decoder, runtime.organism
    decoder.eval().requires_grad_(False)
    block = attach_memory_only(decoder, args.layer, args.rank)
    block.down.weight.requires_grad_(True)
    block.up.weight.requires_grad_(True)
    with torch.no_grad():
        if block.residual_norm() != 0.:
            raise ValueError('The new residual must start at zero output')
    rows, losses = train(decoder, tokenizer, organism, block, args.steps, args.learning_rate)
    block.requires_grad_(False).eval()
    candidate = args.output / 'integrated.pt'
    runtime.save(candidate)
    residual_copy = args.output / f'layer-{args.layer}-residual.pt'
    atomic_save({
        'format': 'spora-qwen-compatible-memory-only-residual-probe-v1',
        'source_checkpoint': str(SOURCE),
        'layer': args.layer,
        'rank': args.rank,
        'state': {
            'down': block.down.weight.detach().cpu(),
            'up': block.up.weight.detach().cpu(),
        },
    }, residual_copy)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during the experiment')
    write(args.output / 'result.json', {
        'format': 'spora-qwen-compatible-memory-only-residual-probe-v1',
        'source_checkpoint': str(SOURCE),
        'candidate_checkpoint': str(candidate),
        'layer': args.layer,
        'rank': args.rank,
        'steps': args.steps,
        'learning_rate': args.learning_rate,
        'memory_sequences': len(rows),
        'losses': losses,
        'candidate_sha256': sha(candidate),
        'residual_sha256': sha(residual_copy),
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'sources': {str(path): digest for path, digest in protected.items()},
        'limitations': [
            'This is a structural memory-path probe, not an open-domain chat evaluation.',
            'Training uses paired finite-memory supervision and does not prove automatic addressing.',
        ],
    })
    print('Candidate written', candidate, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layer', type=int, default=9)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--steps', type=int, default=96)
    parser.add_argument('--learning-rate', type=float, default=2e-4)
    args = parser.parse_args()
    if args.layer < 0 or args.rank < 1 or args.steps < 1 or args.learning_rate <= 0:
        parser.error('Layer, rank and steps must be positive and learning rate must be nonzero')
    main(args)
