"""Probe a shared memory residual with a continuous temporal feature gate."""

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

from audit_awake_multiturn_layers import score_memory
from deepseek_output_aligned_memory import MODEL, sha, torch, write
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated
from spora.language_training import atomic_save
from spora.research_temporal_memory_residual import ContinuousTimeMemoryResidualBlock
from train_awake_dialogue_recovery import memory_logits
from train_awake_feedforward_replay import paired_targets
from train_qwen_compatible_ffn_residual_20261121 import divergence
from train_qwen_temporal_memory_residual_probe_20261123 import SOURCE, make_cases, summary


SEED = 20261123


def attach(decoder, layer_index, rank):
    if layer_index in decoder.layer_indices:
        raise ValueError('Selected layer already owns a feed-forward memory wrapper')
    block = ContinuousTimeMemoryResidualBlock(
        decoder.base.model.layers[layer_index], rank=rank,
        memory_context=decoder._memory_context)
    decoder.base.model.layers[layer_index] = block
    return block


def train(decoder, tokenizer, organism, block, steps, learning_rate):
    rows = paired_targets(decoder, tokenizer, organism)
    parameters = [block.down.weight, block.up.weight, *block.time_gate.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.)
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    losses = []
    for step in range(steps):
        prompt, tail, controls, teacher = rows[order[step % len(rows)]]
        logits = memory_logits(decoder, prompt, tail, controls)
        teacher_loss = divergence(logits, teacher)
        supervised = torch.nn.functional.cross_entropy(
            logits, torch.tensor(tail, device=logits.device))
        loss = .25 * teacher_loss + supervised
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append({'loss': float(loss.detach()),
                       'teacher_kl': float(teacher_loss.detach()),
                       'supervised_ce': float(supervised.detach()),
                       'residual_norm': block.residual_norm()})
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
    args.output.mkdir(parents=True, exist_ok=True)
    protected = {SOURCE: sha(SOURCE), MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors'),
                 MODEL / 'tokenizer.json': sha(MODEL / 'tokenizer.json')}
    started = time.perf_counter()
    torch.manual_seed(SEED)
    tokenizer = __import__('transformers').AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False)
    decoder, organism, _ = load_integrated(SOURCE, load_full_streamed(), MODEL)
    decoder.eval().requires_grad_(False)
    cases = make_cases(organism)
    before = score_memory(decoder, tokenizer, cases)
    block = attach(decoder, args.layer, args.rank)
    block.down.weight.requires_grad_(True)
    block.up.weight.requires_grad_(True)
    block.time_gate.requires_grad_(True)
    if block.residual_norm() != 0.:
        raise ValueError('Continuous residual is not zero initialized')
    train_rows, losses = train(decoder, tokenizer, organism, block, args.steps,
                               args.learning_rate)
    block.requires_grad_(False).eval()
    after = score_memory(decoder, tokenizer, cases)
    candidate = args.output / 'continuous-time-residual.pt'
    atomic_save({'format': 'spora-qwen-continuous-time-memory-residual-probe-v1',
                 'source_checkpoint': str(SOURCE), 'layer': args.layer, 'rank': args.rank,
                 'state': {'down': block.down.weight.detach().cpu(),
                           'up': block.up.weight.detach().cpu(),
                           'time_gate': {name: value.detach().cpu()
                                         for name, value in block.time_gate.state_dict().items()}}},
                candidate)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('Protected source changed during the experiment')
    write(args.output / 'result.json', {
        'format': 'spora-qwen-continuous-time-memory-residual-probe-v1',
        'source_checkpoint': str(SOURCE), 'layer': args.layer, 'rank': args.rank,
        'steps': args.steps, 'learning_rate': args.learning_rate,
        'before': {'summary': summary(before), 'rows': before},
        'after': {'summary': summary(after), 'rows': after},
        'training_sequences': len(train_rows), 'losses': losses,
        'candidate_sha256': sha(candidate), 'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
        'sources': {str(path): digest for path, digest in protected.items()},
        'limitations': ['Research-only state file; not yet supported by durable checkpoint loading.',
                        'Memory address is supplied by the audit harness.'],
    })
    print('Before', summary(before), flush=True)
    print('After', summary(after), flush=True)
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
