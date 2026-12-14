"""Distill a cacheable layer-25 SPORA block from a low-strength teacher blend."""

import argparse
import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'runs/open-base-deps')]

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_multiturn_layers import CEVAL_SUBJECTS, ceval_questions
from audit_awake_native_block import capture, evaluate_with_value_switches, local_prediction
from audit_awake_native_holdout import MEMORY
from train_awake_partial_layer import corpus
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha, torch, write
from spora.language_training import atomic_save
from spora.structure_transfer import SPORALayerBlend, load_native_block
from train_awake_absolute_attention import replay_requests
from train_awake_replacement_replay import load_layer_pair


FIXED = {
    12: Path('runs/awake-layer12-paired-contrast-v1/layer-12.pt'),
    18: Path('runs/awake-native-block-v2/layer-18.pt'),
    21: Path('runs/awake-layer21-fifth-block-v1/layer-21.pt'),
    24: Path('runs/awake-layer24-fourth-block-v1/layer-24.pt'),
    27: Path('runs/awake-layer27-history-replay-v1/layer-27.pt'),
}
START = Path('runs/awake-layer25-projection-prefix-v1/layer-25.pt')
STRENGTH = 0.25


def fit_all(native, ordinary, memory, steps):
    """Fit every student parameter to the blended teacher activations."""
    parameters = [parameter.requires_grad_(True) for parameter in native.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=2e-5, weight_decay=0.)
    rng = __import__('random').Random(44725)
    for step in range(steps):
        row = rng.choice(memory if step % 3 == 0 else ordinary)
        actual, expected = local_prediction(native, row)
        inputs = row[0].to(expected)
        loss = (actual - expected).square().mean() / (expected - inputs).square().mean().clamp_min(1e-8)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        if (step + 1) % 32 == 0:
            print('Full block alignment', step + 1, 'relative error', round(loss.item(), 5), flush=True)
    native.requires_grad_(False)


def load_block(path, decoder, index, source_digest, base_digest):
    report = read(path.parent / 'result.json')
    return load_native_block(path, decoder.base, index,
                             checkpoint_digest=source_digest,
                             base_digest=base_digest,
                             candidate_digest=report['candidate_sha256'])


def main(output, ceval, steps):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    fixed = {index: root / path for index, path in FIXED.items()}
    start = root / START
    protected = {SOURCE: sha(SOURCE), MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors'), start: sha(start)}
    protected.update({path: sha(path) for path in fixed.values()})
    source_digest = protected[SOURCE]
    base_digest = protected[MODEL / 'model.safetensors']
    started = time.perf_counter()

    decoder, tokenizer, _, _, organism, _ = load_layer_pair()
    layers = decoder.base.model.layers
    for index, path in fixed.items():
        layers[index] = load_block(path, decoder, index, source_digest, base_digest)
    candidate = load_block(start, decoder, 25, source_digest, base_digest)
    teacher = layers[25]
    position_limit = min([candidate.max_length] + [layers[index].max_length for index in fixed])

    ordinary_requests = [(tokenizer.encode(text, add_special_tokens=False)[:192], {}) for text in corpus()]
    memory_requests = replay_requests(organism, tokenizer) + replay_requests(organism, tokenizer, value_offset=2)
    proxy = SPORALayerBlend(teacher, candidate, STRENGTH).eval()
    layers[25] = proxy
    ordinary_targets = capture(decoder, proxy, ordinary_requests)
    memory_targets = capture(decoder, proxy, memory_requests)

    student = copy.deepcopy(candidate).requires_grad_(False).eval()
    layers[25] = student
    _, held_memory = history_cases(organism, HISTORY)
    changed = [(key, name, (earlier + 2) % 8, (current + 2) % 8) for key, name, earlier, current in HISTORY]
    _, alternate_memory = history_cases(organism, changed)
    questions = list(ceval_questions(ceval, tokenizer))
    results = {}

    def score(name):
        results[name] = evaluate_with_value_switches(
            decoder, tokenizer, held_memory, alternate_memory, questions, position_limit)
        print(name, results[name]['summary'], flush=True)

    score('starting_candidate')
    # The shared fitter reports the held-out residual internally; its inputs are
    # produced by the blended teacher, while the student remains one cacheable block.
    fit_all(student, ordinary_targets[8:], memory_targets, steps)
    score('distilled')
    candidate_path = output / 'layer-25.pt'
    metadata = dict(format='spora-qwen-layer-replacement-candidate-v1', layer=25,
                    width=student.width, heads=student.block.heads, max_length=student.max_length,
                    base_weight_sha256=base_digest, source_sha256=source_digest)
    atomic_save(dict(metadata=metadata,
                     state={name: value.cpu() for name, value in student.state_dict().items()}), candidate_path)
    digest = sha(candidate_path)
    layers[25] = load_native_block(candidate_path, decoder.base, 25,
                                   checkpoint_digest=source_digest, base_digest=base_digest,
                                   candidate_digest=digest)
    score('reloaded')
    if results['distilled'] != results['reloaded']:
        raise ValueError('Reloaded distilled block changed evaluation results')
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during distillation')
    output.mkdir(parents=True, exist_ok=True)
    write(output / 'result.json', dict(
        format='spora-layer25-blend-distillation-v1', strength=STRENGTH, steps=steps,
        position_limit=position_limit, candidate_sha256=digest, results=results,
        ordinary_sequences=len(ordinary_targets), memory_sequences=len(memory_targets),
        sources={str(path): digest for path, digest in protected.items()},
        seconds=time.perf_counter() - started, peak_gpu_bytes=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=96)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('Expected a positive step count')
    main(args.output, args.ceval, args.steps)
