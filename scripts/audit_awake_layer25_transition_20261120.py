"""Measure progressive strength for the sixth native SPORA block."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]

import torch

from audit_awake_multiturn_layers import ceval_questions, score_ceval
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha
from train_awake_replacement_replay import load_layer_pair
from spora.structure_transfer import SPORALayerBlend, load_native_block


FIXED = {
    12: ROOT / 'runs/awake-layer12-paired-contrast-v1/layer-12.pt',
    18: ROOT / 'runs/awake-native-block-v2/layer-18.pt',
    21: ROOT / 'runs/awake-layer21-fifth-block-v1/layer-21.pt',
    24: ROOT / 'runs/awake-layer24-fourth-block-v1/layer-24.pt',
    27: ROOT / 'runs/awake-layer27-history-replay-v1/layer-27.pt',
}
CANDIDATE = ROOT / 'runs/awake-layer25-projection-prefix-v1/layer-25.pt'
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def load_block(path, decoder, index, checkpoint_digest, base_digest):
    report = read(path.parent / 'result.json')
    return load_native_block(path, decoder.base, index,
                             checkpoint_digest=checkpoint_digest,
                             base_digest=base_digest,
                             candidate_digest=report['candidate_sha256'])


@torch.inference_mode()
def main(output, ceval):
    if output.exists():
        raise FileExistsError(output)
    source_digest = sha(SOURCE)
    base_digest = sha(MODEL / 'model.safetensors')
    decoder, tokenizer, _, _, organism, _ = load_layer_pair()
    layers = decoder.base.model.layers

    loaded = {}
    for index, path in FIXED.items():
        block = load_block(path, decoder, index, source_digest, base_digest)
        layers[index] = block
        loaded[index] = sha(path)
    candidate = load_block(CANDIDATE, decoder, 25, source_digest, base_digest)
    teacher = layers[25]
    position_limit = min([candidate.max_length] + [layers[index].max_length for index in FIXED])
    questions = list(ceval_questions(ceval, tokenizer))
    results = {}
    for fraction in FRACTIONS:
        layers[25] = SPORALayerBlend(teacher, candidate, fraction).eval()
        rows = score_ceval(decoder, questions, position_limit)
        summary = {'ceval': sum(row['choice'] == row['expected'] for row in rows),
                   'total': sum(row['choice'] is not None for row in rows)}
        # Blended layers intentionally disable KV cache; memory scoring is therefore
        # teacher-forced only in this probe and remains outside the strength decision.
        results[str(fraction)] = {'summary': summary, 'ceval': rows}
        print(fraction, summary, flush=True)
    layers[25] = teacher
    if sha(SOURCE) != source_digest or sha(MODEL / 'model.safetensors') != base_digest:
        raise ValueError('Protected source changed during transition audit')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        'format': 'spora-layer-transition-audit-v1',
        'layer': 25,
        'fractions': FRACTIONS,
        'fixed_layers': loaded,
        'candidate_sha256': sha(CANDIDATE),
        'source_sha256': source_digest,
        'base_sha256': base_digest,
        'position_limit': position_limit,
        'results': results,
        'memory_probe': 'omitted because SPORALayerBlend rejects KV-cache generation',
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ceval', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.ceval)
