"""Paired no-memory language probe of the two existing replacement blocks."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'runs/open-base-deps')]

import torch
from audit_awake_language_layers import load_layer_pair
from deepseek_output_aligned_memory import MODEL, SOURCE, sha
from scripts.deepseek_spora_runtime_chat import CHECKPOINT
from scripts.deepseek_addressed_read import closed_think_inputs
from scripts.deepseek_spora_readout_ablation_20261127 import FILLER
from spora.language_training import frozen_digest
from spora.structure_transfer import SPORALayerReplacement

OUT = ROOT / 'runs/research/readout-layer-factor-20261127-v1'
CASES = (('小林', '酸奶'), ('阿宁', '豆浆'))
LIMIT = 96


def save(rows, complete, started, hashes):
    payload = {'status': 'complete' if complete else 'in_progress', 'rows': rows,
               'source_hashes': hashes, 'max_new_tokens': LIMIT,
               'seconds': time.perf_counter() - started,
               'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
               'limitations': ['Two authored cases; not an independent chat evaluation.',
                               'Memory is off; fact is explicitly included in the prompt.',
                               'Short and long inputs differ in both length and content.',
                               'Single layers are the existing jointly used weights, not individually trained.',
                               'Closing thinking and greedy decoding are diagnostic interventions.']}
    tmp = OUT / 'result.tmp'
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(OUT / 'result.json')


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    if SOURCE.resolve() != CHECKPOINT.resolve():
        raise ValueError('The source is not the previous diagnostic checkpoint')
    paths = (SOURCE, MODEL / 'model.safetensors', MODEL / 'tokenizer.json', MODEL / 'tokenizer_config.json')
    hashes = {str(path): sha(path) for path in paths}
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    decoder, tokenizer, originals, replacements, organism, state = load_layer_pair()
    if tuple(sorted(originals)) != (6, 12) or not all(
        isinstance(replacements[i], SPORALayerReplacement) for i in (6, 12)):
        raise ValueError('Unexpected layer inventory')
    digest = frozen_digest(organism, state)
    arms = (('none', ()), ('layer6', (6,)), ('layer12', (12,)), ('both', (6, 12)))
    rows = []
    try:
        for label, active in arms:
            for index in (6, 12):
                decoder.base.model.layers[index] = replacements[index] if index in active else originals[index]
            for name, expected in CASES:
                for context in ('short', 'repeated_long'):
                    text = (FILLER * 3 if context == 'repeated_long' else '')
                    text += f'{name}现在喜欢喝{expected}。{name}现在喜欢哪种饮料？请简短回答。'
                    inputs = closed_think_inputs(tokenizer, text, 'cuda')
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    with torch.inference_mode():
                        ids = decoder.generate(**inputs, use_cache=True, max_new_tokens=LIMIT,
                                               do_sample=False, temperature=None, top_p=None,
                                               pad_token_id=tokenizer.pad_token_id,
                                               eos_token_id=tokenizer.eos_token_id)
                    torch.cuda.synchronize()
                    tail = ids[0, inputs['input_ids'].shape[1]:].tolist()
                    answer = tokenizer.decode(tail, skip_special_tokens=True).strip()
                    row = {'arm': label, 'active_layers': list(active), 'name': name, 'context': context,
                           'question': text, 'input_ids': inputs['input_ids'][0].tolist(), 'expected': expected,
                           'answer': answer, 'output_ids': tail, 'ended_eos': tokenizer.eos_token_id in tail,
                           'contains_expected': expected in answer, 'contains_background': '窗边' in answer,
                           'seconds': time.perf_counter() - begin}
                    rows.append(row)
                    save(rows, False, started, hashes)
                    print(json.dumps({'completed': len(rows), 'arm': label, 'name': name,
                                      'context': context, 'answer': answer}, ensure_ascii=False), flush=True)
    finally:
        for index in (6, 12):
            decoder.base.model.layers[index] = replacements[index]
    if frozen_digest(organism, state) != digest or any(sha(path) != hashes[str(path)] for path in paths):
        raise ValueError('Protected input changed')
    save(rows, True, started, hashes)


if __name__ == '__main__':
    main()
