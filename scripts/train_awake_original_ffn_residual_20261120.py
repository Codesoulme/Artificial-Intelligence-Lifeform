"""Train a zero initialized SPORA residual beside an original Qwen FFN."""

import argparse
import random
import time
from pathlib import Path

from audit_awake_multiturn_layers import CASES, conversation, ceval_questions
from audit_awake_fourth_block import ADDITIONAL_MEMORY
from audit_awake_native_holdout import FRESH_MEMORY, MEMORY
from audit_awake_native_interpolation import count_switches, paired_states
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.language_training import atomic_save
from spora.research_lowrank_residual import ZeroInitLowRankLinear
from spora.structure_transfer import load_native_block
from train_awake_native_outputs import cache_language_targets, divergence, memory_batches
from train_awake_replacement_replay import answer_logits, load_layer_pair


DEFAULT_FIXED = {
    12: Path('runs/awake-layer12-paired-contrast-v1/layer-12.pt'),
    15: Path('runs/awake-layer15-tenth-block-v1/layer-15.pt'),
    18: Path('runs/awake-native-block-v2/layer-18.pt'),
    21: Path('runs/awake-layer21-fifth-block-v1/layer-21.pt'),
    24: Path('runs/awake-layer24-fourth-block-v1/layer-24.pt'),
    25: Path('runs/awake-layer25-seventh-block-v1/layer-25.pt'),
    26: Path('runs/awake-layer26-eighth-block-v3/layer-26.pt'),
    27: Path('runs/awake-layer27-history-replay-v1/layer-27.pt'),
}
SEED = 91209


def load_fixed(decoder, paths):
    base = decoder.base
    source_digest, base_digest = sha(SOURCE), sha(MODEL / 'model.safetensors')
    loaded = {}
    for index, path in sorted(paths.items()):
        report = read(path.parent / 'result.json')
        candidate = load_native_block(path, base, index, checkpoint_digest=source_digest,
                                      base_digest=base_digest,
                                      candidate_digest=report['candidate_sha256'])
        base.model.layers[index] = candidate
        loaded[index] = report['candidate_sha256']
    return loaded


@torch.inference_mode()
def score(decoder, tokenizer, organism, ceval, subjects, limit):
    questions = list(ceval_questions(ceval, tokenizer, subjects))
    choices = []
    from audit_awake_multiturn_layers import score_ceval, score_memory

    choices = score_ceval(decoder, questions, limit)
    dialogues = [conversation(decoder, tokenizer, case, limit, decoding=dict(limit=48)) for case in CASES]
    suites = {
        'earlier': paired_states(organism, MEMORY),
        'fresh': paired_states(organism, FRESH_MEMORY, offset=5),
        'additional': paired_states(organism, ADDITIONAL_MEMORY, offset=3),
    }
    memory = {}
    for name, (first, shifted) in suites.items():
        left = score_memory(decoder, tokenizer, first)
        right = score_memory(decoder, tokenizer, shifted)
        memory[name] = dict(first=left, shifted=right)
    summary = dict(
        ceval_correct=sum(row['choice'] == row['expected'] for row in choices),
        ceval_total=sum(row['choice'] is not None for row in choices),
        dialogue_correct=sum(turn['correct'] for group in dialogues for turn in group),
        dialogue_eos=sum(turn['eos'] for group in dialogues for turn in group),
    )
    for name, rows in memory.items():
        summary[f'{name}_read'] = sum(row['correct'] for row in rows['first'])
        summary[f'{name}_switches'] = count_switches(rows['first'], rows['shifted'])
    return dict(summary=summary, ceval=choices, dialogue=dialogues, memory=memory)


def train(decoder, tokenizer, organism, steps, rank, reference_weight, memory_weight):
    from train_awake_dialogue_recovery import dialogue_cases, memory_logits

    examples = list(dialogue_cases(tokenizer)[::2])
    language = cache_language_targets(decoder, examples)
    from train_awake_feedforward_replay import paired_targets

    memory = paired_targets(decoder, tokenizer, organism)
    batches = memory_batches(memory, contrast_weight=.5)
    if not language or not batches:
        raise ValueError('Training curriculum is empty')
    adapter = ZeroInitLowRankLinear(decoder.base.model.layers[9].mlp.down_proj, rank,
                                    parameter_dtype=torch.float32)
    decoder.base.model.layers[9].mlp.down_proj = adapter
    with torch.no_grad():
        probe = torch.randn(1, 3, adapter.base.in_features, device='cuda', dtype=adapter.base.weight.dtype)
        before = adapter.base(probe)
        after = adapter(probe)
    if not torch.equal(before, after):
        raise ValueError('Zero initialized residual changed the initial projection')
    parameters = [adapter.down, adapter.up]
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, weight_decay=0.)
    order = list(range(len(language)))
    random.Random(SEED).shuffle(order)
    losses = []
    for step in range(steps):
        prompt, tail, teacher = language[order[step % len(order)]]
        logits = answer_logits(decoder, prompt, tail)
        language_kl = divergence(logits, teacher)
        reference = torch.nn.functional.cross_entropy(logits, torch.tensor(tail, device=logits.device))
        loss = language_kl + reference_weight * reference
        memory_value = 0.
        contrast_value = 0.
        if step % 3 == 0:
            batch = batches[(step // 3) % len(batches)]
            terms = []
            for (prompt, tail, kwargs, teacher), contrast in batch:
                actual = memory_logits(decoder, prompt, tail, kwargs)
                memory_loss = divergence(actual, teacher)
                value_loss = torch.nn.functional.cross_entropy(actual, torch.tensor(tail, device=actual.device))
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
        losses.append(dict(language_kl=float(language_kl.detach()), reference_ce=float(reference.detach()),
                           memory_kl=memory_value, memory_contrast=contrast_value,
                           residual_norm=adapter.residual_norm()))
        if (step + 1) % 24 == 0:
            window = losses[-24:]
            print('Step', step + 1, {key: sum(row[key] for row in window) / len(window)
                                     for key in window[0]}, flush=True)
    adapter.requires_grad_(False).eval()
    return adapter, losses, len(language), len(batches)


def main(args):
    output = args.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    fixed = {index: Path(path) for index, path in DEFAULT_FIXED.items()}
    protected = {SOURCE: sha(SOURCE), MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors')}
    protected.update({path: sha(path) for path in fixed.values()})
    started = time.perf_counter()
    torch.manual_seed(SEED)
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    loaded = load_fixed(decoder, fixed)
    limit = min(decoder.base.model.layers[index].max_length for index in loaded)
    base_layer = decoder.base.model.layers[9]
    if hasattr(base_layer.mlp.down_proj, 'base'):
        raise ValueError('Layer 9 already has a residual adapter')
    base_result = score(decoder, tokenizer, organism, args.ceval, args.subjects, limit)
    adapter, losses, language_count, batch_count = train(
        decoder, tokenizer, organism, args.steps, args.rank, args.reference_weight, args.memory_weight)
    adapted_result = score(decoder, tokenizer, organism, args.ceval, args.subjects, limit)
    adapter_path = output / 'layer-9-ffn-residual.pt'
    atomic_save({'format': 'spora-original-ffn-lowrank-residual-v1', 'layer': 9, 'rank': args.rank,
                 'source_sha256': protected[SOURCE], 'base_sha256': protected[MODEL / 'model.safetensors'],
                 'fixed_layers': loaded,
                 'state': {'down': adapter.down.detach().cpu(), 'up': adapter.up.detach().cpu()}}, adapter_path)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during the experiment')
    write(output / 'result.json', dict(format='spora-original-ffn-lowrank-residual-diagnostic-v1', layer=9,
                                       rank=args.rank, steps=args.steps, reference_weight=args.reference_weight,
                                       memory_weight=args.memory_weight, before=base_result, after=adapted_result,
                                       subjects=args.subjects,
                                       losses=losses, language_sequences=language_count,
                                       memory_batches=batch_count, fixed_layers=loaded,
                                       adapter_sha256=sha(adapter_path), seconds=time.perf_counter()-started,
                                       peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                                       sources={str(path): digest for path, digest in protected.items()}))
    print('Before', base_result['summary'], flush=True)
    print('After', adapted_result['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--subjects', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=96)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--reference-weight', type=float, default=.25)
    parser.add_argument('--memory-weight', type=float, default=.5)
    args = parser.parse_args()
    if args.steps < 1 or args.rank < 1 or args.reference_weight < 0 or args.memory_weight < 0:
        parser.error('Steps, rank and loss weights must be nonnegative, with positive steps and rank')
    main(args)
