"""Check cached and uncached generation for the distilled layer-25 candidate."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'runs/open-base-deps')]

import torch

from audit_awake_feedforward_memory import HISTORY, history_cases
from audit_awake_multiturn_layers import CASES, encode
from deepseek_output_aligned_memory import MODEL, SOURCE, read, sha
from spora.structure_transfer import load_native_block
from train_awake_replacement_replay import load_layer_pair


FIXED = {
    12: ROOT / 'runs/awake-layer12-paired-contrast-v1/layer-12.pt',
    18: ROOT / 'runs/awake-native-block-v2/layer-18.pt',
    21: ROOT / 'runs/awake-layer21-fifth-block-v1/layer-21.pt',
    24: ROOT / 'runs/awake-layer24-fourth-block-v1/layer-24.pt',
    27: ROOT / 'runs/awake-layer27-history-replay-v1/layer-27.pt',
}
LAYER25 = ROOT / 'runs/awake-layer25-blend-distill-v8/layer-25.pt'
LAYER26 = ROOT / 'runs/awake-layer26-eighth-block-v3/layer-26.pt'
LAYER27 = ROOT / 'runs/awake-layer27-ninth-block-v1/layer-27.pt'


def load_block(path, decoder, index, source_digest, base_digest):
    report = read(path.parent / 'result.json')
    return load_native_block(path, decoder.base, index,
                             checkpoint_digest=source_digest, base_digest=base_digest,
                             candidate_digest=report['candidate_sha256'])


@torch.inference_mode()
def generate(decoder, tokenizer, prompt, controls, use_cache, limit=48):
    kwargs = dict(controls)
    kwargs['use_cache'] = use_cache
    inputs = torch.tensor([prompt], device='cuda')
    output = decoder.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                              max_new_tokens=limit, do_sample=False,
                              pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                              **kwargs)
    tokens = output[0, len(prompt):].tolist()
    return {'tokens': tokens, 'text': tokenizer.decode(tokens, skip_special_tokens=True).strip(),
            'eos': bool(tokens and tokens[-1] == tokenizer.eos_token_id)}


def main(output, candidate_path, candidate_layer):
    if output.exists():
        raise FileExistsError(output)
    source_digest, base_digest = sha(SOURCE), sha(MODEL / 'model.safetensors')
    candidate_digest = sha(candidate_path)
    candidate_report = read(candidate_path.parent / 'result.json')
    if candidate_report['candidate_sha256'] != candidate_digest:
        raise ValueError('Candidate digest differs from its report')
    decoder, tokenizer, originals, _, organism, _ = load_layer_pair()
    layers = decoder.base.model.layers
    for index, path in FIXED.items():
        layers[index] = load_block(path, decoder, index, source_digest, base_digest)
    if candidate_layer == 15 or candidate_layer >= 26:
        layers[25] = load_block(LAYER25, decoder, 25, source_digest, base_digest)
    if candidate_layer == 15 or candidate_layer >= 27:
        layers[26] = load_block(LAYER26, decoder, 26, source_digest, base_digest)
    if candidate_layer == 15:
        layers[27] = load_block(LAYER27, decoder, 27, source_digest, base_digest)
    layers[candidate_layer] = load_block(candidate_path, decoder, candidate_layer,
                                         source_digest, base_digest)

    prompts = [(case[0], encode(tokenizer, [{'role': 'user', 'content': case[0]}])) for case in CASES[:4]]
    _, memory_rows = history_cases(organism, HISTORY)
    cases = [('ordinary', question, prompt, {}) for question, prompt in prompts]
    cases += [('memory', row[0], encode(tokenizer, [{'role': 'user', 'content': row[0]}]), row[2])
              for row in memory_rows[:4]]
    rows = []
    for kind, question, prompt, controls in cases:
        uncached = generate(decoder, tokenizer, prompt, controls, False)
        cached = generate(decoder, tokenizer, prompt, controls, True)
        rows.append({'kind': kind, 'question': question, 'uncached': uncached, 'cached': cached,
                     'same_tokens': uncached['tokens'] == cached['tokens']})
        print(kind, question, rows[-1]['same_tokens'], flush=True)
    if sha(SOURCE) != source_digest or sha(MODEL / 'model.safetensors') != base_digest:
        raise ValueError('Protected source changed during cache audit')
    output.write_text(json.dumps({
        'format': 'spora-layer-cache-audit-v1', 'candidate_layer': candidate_layer,
        'candidate_sha256': candidate_digest,
        'source_sha256': source_digest, 'base_sha256': base_digest,
        'fixed_layers': {str(index): sha(path) for index, path in FIXED.items()},
        'rows': rows, 'same_tokens': sum(row['same_tokens'] for row in rows), 'total': len(rows),
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--candidate-layer', type=int, choices=(15, 25, 26, 27), default=25)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.candidate, args.candidate_layer)
