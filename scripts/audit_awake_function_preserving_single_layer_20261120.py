"""Audit a Qwen-compatible SPORA representation on one active layer."""

import argparse
import time
from pathlib import Path

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_multiturn_layers import CEVAL_SUBJECTS, ceval_questions
from audit_awake_native_block import evaluate_with_value_switches
from deepseek_output_aligned_memory import MODEL, SOURCE, sha, torch, write
from spora.pretrained_attention import SPORAPretrainedBlock
from train_awake_replacement_replay import load_layer_pair, switch


def main(output, ceval, layer_index):
    if output.exists():
        raise FileExistsError(output)
    sources = {SOURCE: sha(SOURCE), MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors')}
    sources.update({ceval / f'{subject}.parquet': sha(ceval / f'{subject}.parquet')
                    for subject in CEVAL_SUBJECTS})
    started = time.perf_counter()
    decoder, tokenizer, originals, replacements, organism, _ = load_layer_pair()
    if layer_index not in replacements:
        raise ValueError(f'Layer {layer_index} is not an active replacement')
    switch(decoder, originals)
    candidate = SPORAPretrainedBlock(originals[layer_index]).eval()
    questions = list(ceval_questions(ceval, tokenizer))
    _, held_memory = history_cases(organism)
    changed = [(key, name, (earlier + 2) % 8, (current + 2) % 8)
               for key, name, earlier, current in HISTORY]
    _, alternate_memory = history_cases(organism, changed)
    limit = decoder.base.config.max_position_embeddings
    results = {}
    for name, layer in (('original', originals[layer_index]), ('qwen_compatible', candidate)):
        decoder.base.model.layers[layer_index] = layer
        results[name] = evaluate_with_value_switches(
            decoder, tokenizer, held_memory, alternate_memory, questions, limit)
        print(name, results[name]['summary'], flush=True)

    if any(sha(path) != digest for path, digest in sources.items()):
        raise ValueError('A source checkpoint or evaluation shard changed')
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, {
        'format': 'spora-qwen-compatible-single-layer-audit-v1',
        'layer': layer_index,
        'results': results,
        'sources': {str(path): digest for path, digest in sources.items()},
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--layer', type=int, default=6)
    args = parser.parse_args()
    if not args.ceval.is_dir():
        parser.error('C-Eval directory does not exist')
    main(args.output, args.ceval, args.layer)
