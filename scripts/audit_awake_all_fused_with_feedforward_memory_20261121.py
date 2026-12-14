"""Compare function-preserving projection migration with a small SPORA read branch."""

import argparse
import time
from pathlib import Path

from audit_awake_language_layers import load_layer_pair
from audit_awake_original_all_control_20261121 import evaluate
from deepseek_output_aligned_memory import MODEL, SOURCE, sha, torch, write
from train_awake_replacement_replay import switch


def main(output: Path, ceval: Path, fraction: float):
    if output.exists():
        raise FileExistsError(output)
    subjects = ('high_school_chinese', 'logic', 'middle_school_mathematics')
    protected = {
        Path(__file__).resolve(): sha(Path(__file__).resolve()),
        SOURCE: sha(SOURCE),
        MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors'),
        MODEL / 'tokenizer.json': sha(MODEL / 'tokenizer.json'),
        MODEL / 'tokenizer_config.json': sha(MODEL / 'tokenizer_config.json'),
        **{ceval / f'{subject}.parquet': sha(ceval / f'{subject}.parquet') for subject in subjects},
    }
    started = time.perf_counter()
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    switch(decoder, originals)
    position_limit = decoder.base.config.max_position_embeddings

    # Establish the all-original language baseline with the state branch disabled.
    for index in decoder.layer_indices:
        decoder.use_feedforward_memory(index, fraction=0.)
    baseline = evaluate(decoder, tokenizer, organism, ceval, position_limit)

    migrated = tuple(decoder.migrate_pretrained_blocks())
    fused = evaluate(decoder, tokenizer, organism, ceval, position_limit)

    for index in decoder.layer_indices:
        decoder.use_feedforward_memory(index, fraction=fraction)
    fused_with_memory = evaluate(decoder, tokenizer, organism, ceval, position_limit)

    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during the audit')
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, {
        'format': 'spora-all-fused-feedforward-memory-control-v1',
        'migrated_layers': list(migrated),
        'memory_layers': list(decoder.layer_indices),
        'feedforward_fraction': fraction,
        'baseline': baseline,
        'fused': fused,
        'fused_with_memory': fused_with_memory,
        'sources': {str(path): digest for path, digest in protected.items()},
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })
    print('baseline', baseline['summary'], flush=True)
    print('fused', fused['summary'], flush=True)
    print('fused_with_memory', fused_with_memory['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--fraction', type=float, default=.05)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.ceval.is_dir() or not 0. <= args.fraction <= 1.:
        parser.error('Expected an existing C-Eval directory and a fraction in [0, 1]')
    main(args.output, args.ceval, args.fraction)
