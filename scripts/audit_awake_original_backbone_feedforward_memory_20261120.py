"""Measure native memory injection inside an original Qwen2 feed-forward path."""

import argparse
import time
from pathlib import Path

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_multiturn_layers import CEVAL_SUBJECTS, ceval_questions, score_memory
from audit_awake_native_block import evaluate_with_value_switches
from audit_awake_native_interpolation import FRESH, count_switches, paired_states
from deepseek_output_aligned_memory import MODEL, SOURCE, sha, torch, write
from train_awake_replacement_replay import load_layer_pair, switch


def main(output, ceval, layer_index, fractions):
    if output.exists():
        raise FileExistsError(output)
    sources = {SOURCE: sha(SOURCE), MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors')}
    sources.update({ceval / f'{subject}.parquet': sha(ceval / f'{subject}.parquet')
                    for subject in CEVAL_SUBJECTS})
    started = time.perf_counter()
    decoder, tokenizer, originals, replacements, organism, _ = load_layer_pair()
    if layer_index not in decoder.layer_indices:
        raise ValueError(f'Layer {layer_index} is not a configured memory layer')
    switch(decoder, originals)
    questions = list(ceval_questions(ceval, tokenizer))
    _, held_memory = history_cases(organism)
    changed = [(key, name, (earlier + 2) % 8, (current + 2) % 8)
               for key, name, earlier, current in HISTORY]
    _, alternate_memory = history_cases(organism, changed)
    fresh_memory, fresh_alternate = paired_states(organism, FRESH, offset=5)
    limit = decoder.base.config.max_position_embeddings
    results = {}
    for fraction in fractions:
        decoder.use_feedforward_memory(layer_index, fraction=fraction)
        name = f'fraction_{fraction:g}'
        results[name] = evaluate_with_value_switches(
            decoder, tokenizer, held_memory, alternate_memory, questions, limit)
        first = score_memory(decoder, tokenizer, fresh_memory)
        second = score_memory(decoder, tokenizer, fresh_alternate)
        results[name]['fresh_memory'] = first
        results[name]['fresh_alternate'] = second
        results[name]['summary']['fresh_memory_correct'] = sum(row['correct'] for row in first)
        results[name]['summary']['fresh_switches'] = count_switches(first, second)
        print(name, results[name]['summary'], flush=True)
    if any(sha(path) != digest for path, digest in sources.items()):
        raise ValueError('A source checkpoint or evaluation shard changed')
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, {
        'format': 'spora-original-backbone-feedforward-memory-audit-v1',
        'layer': layer_index,
        'fractions': fractions,
        'results': results,
        'sources': {str(path): digest for path, digest in sources.items()},
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--layer', type=int, default=5)
    parser.add_argument('--fraction', type=float, action='append',
                        default=[0., .05, .15, .3, .5])
    args = parser.parse_args()
    if not args.ceval.is_dir() or not args.fraction or any(not 0. <= value <= 1. for value in args.fraction):
        parser.error('Expected a C-Eval directory and fractions in [0, 1]')
    main(args.output, args.ceval, args.layer, args.fraction)
