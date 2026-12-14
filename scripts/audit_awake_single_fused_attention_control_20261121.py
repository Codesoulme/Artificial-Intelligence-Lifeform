"""Evaluate one function-preserving fused attention on the original backbone."""

import argparse
from pathlib import Path

from audit_awake_language_layers import load_layer_pair
from audit_awake_original_all_control_20261121 import evaluate
from deepseek_output_aligned_memory import MODEL, SOURCE, sha, torch, write
from spora.pretrained_attention import SPORAFusedAttention
from train_awake_replacement_replay import switch


def main(output: Path, ceval: Path, index: int):
    if output.exists():
        raise FileExistsError(output)
    decoder, tokenizer, originals, replacements, organism, _ = load_layer_pair()
    if index in replacements or index in decoder.layer_indices:
        raise ValueError('The selected layer must be an unwrapped original layer')
    switch(decoder, originals)
    layer = decoder.base.model.layers[index]
    original_attention = layer.self_attn
    fused_attention = SPORAFusedAttention(original_attention, keep_groups=True).eval()
    protected = {
        SOURCE: sha(SOURCE),
        MODEL / 'model.safetensors': sha(MODEL / 'model.safetensors'),
        MODEL / 'tokenizer.json': sha(MODEL / 'tokenizer.json'),
        MODEL / 'tokenizer_config.json': sha(MODEL / 'tokenizer_config.json'),
    }
    try:
        baseline = evaluate(decoder, tokenizer, organism, ceval, decoder.base.config.max_position_embeddings)
        layer.self_attn = fused_attention
        fused = evaluate(decoder, tokenizer, organism, ceval, decoder.base.config.max_position_embeddings)
    finally:
        layer.self_attn = original_attention
        switch(decoder, replacements)
    if any(sha(path) != digest for path, digest in protected.items()):
        raise ValueError('A protected source changed during the audit')
    write(output, {
        'format': 'spora-single-fused-attention-control-v1',
        'layer': index,
        'baseline': baseline,
        'fused': fused,
        'sources': {str(path): digest for path, digest in protected.items()},
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(),
    })
    print('baseline', baseline['summary'], flush=True)
    print('fused', fused['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--index', type=int, default=9)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.ceval.is_dir():
        parser.error('C-Eval directory does not exist')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    main(args.output, args.ceval, args.index)
