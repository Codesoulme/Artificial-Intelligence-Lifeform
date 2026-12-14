"""Verify persistence of an in-layer memory strength across checkpoint reload."""

import argparse
import gc
import time
from pathlib import Path

from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, sha, torch, write
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from spora.integrated_checkpoint import load_integrated, save_integrated
from spora.structure_transfer import SPORALayerReplacement
from train_awake_absolute_attention import replay_requests


def generate(decoder, tokenizer, prompt, controls):
    inputs = torch.tensor([prompt], device='cuda')
    generation = dict(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        use_cache=True,
        do_sample=False,
        temperature=None,
        top_p=None,
        max_new_tokens=16,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    generation.update(dict(controls))
    generation['use_cache'] = True
    output = decoder.generate(**generation)
    return output[0, len(prompt):].tolist()


def main(output, fraction, layer_index):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / 'integrated.pt'
    source_digest = sha(SOURCE)
    base_digest = sha(MODEL / 'model.safetensors')
    started = time.perf_counter()
    decoder, tokenizer, _, _, organism, state = load_layer_pair()
    decoder.use_feedforward_memory(layer_index, fraction=fraction)
    replacements = {
        index: layer for index, layer in enumerate(decoder.base.model.layers)
        if isinstance(layer, SPORALayerReplacement)
    }
    save_integrated(
        checkpoint,
        organism,
        state,
        decoder.reader,
        MODEL,
        decoder.layer_indices,
        replacements=replacements,
        output_adapter=decoder.output_adapter,
        feedforward_fractions={layer_index: fraction},
    )
    requests = replay_requests(organism, tokenizer)
    ordinary_prompt = requests[0][0]
    memory_prompt, memory_controls = requests[0]
    before = {
        'ordinary': generate(decoder, tokenizer, ordinary_prompt, {}),
        'memory': generate(decoder, tokenizer, memory_prompt, memory_controls),
        'fraction': float(decoder.base.model.layers[layer_index].feedforward_fraction),
    }
    del decoder, organism, state
    gc.collect()
    torch.cuda.empty_cache()

    base = load_full_streamed()
    reloaded, reloaded_organism, reloaded_state = load_integrated(checkpoint, base, MODEL,
                                                                    individual_device='cpu')
    after = {
        'ordinary': generate(reloaded, tokenizer, ordinary_prompt, {}),
        'memory': generate(reloaded, tokenizer, memory_prompt, memory_controls),
        'fraction': float(reloaded.base.model.layers[layer_index].feedforward_fraction),
    }
    if before != after:
        raise ValueError('Reloaded checkpoint changed the configured memory behavior')
    if sha(SOURCE) != source_digest or sha(MODEL / 'model.safetensors') != base_digest:
        raise ValueError('A protected source changed during the audit')
    write(output / 'result.json', {
        'format': 'spora-feedforward-memory-checkpoint-reload-v1',
        'layer': layer_index,
        'fraction': fraction,
        'checkpoint_sha256': sha(checkpoint),
        'source_sha256': source_digest,
        'base_sha256': base_digest,
        'before': before,
        'after': after,
        'seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })
    print('Reload parity passed', before, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layer', type=int, default=5)
    parser.add_argument('--fraction', type=float, default=.05)
    args = parser.parse_args()
    if not 0. <= args.fraction <= 1.:
        parser.error('Fraction must be in [0, 1]')
    main(args.output, args.fraction, args.layer)
