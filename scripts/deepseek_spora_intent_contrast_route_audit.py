"""Combine an experimental intent gate and a previously frozen dense audit."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'runs/open-base-deps')]
import torch
from torch import nn
from torch.nn import functional as F
from scripts import deepseek_local_baseline as base
from scripts.deepseek_spora_dense_route_diagnostic import NEW_QUERIES
from scripts.deepseek_spora_full_stream_loader import load_full_streamed
from scripts.deepseek_spora_intent_contrast_probe import OUT as PROBE
from scripts.deepseek_spora_memory_answer_distill import OUTPUT as PAIR, _load_candidate

OUT = ROOT / 'runs/deepseek-spora-intent-contrast-route-audit-20261116.json'
DENSE = ROOT / 'runs/deepseek-spora-dense-route-generalization-20261116.json'


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    paths = {'base': base.MODEL / 'model.safetensors', 'layer6': PAIR / 'layer-6.pt',
             'layer12': PAIR / 'layer-12.pt', 'gate': PROBE / 'gate.pt',
             'gate_report': PROBE / 'result.json', 'dense': DENSE}
    hashes = {key: base.sha(path) for key, path in paths.items()}
    gate_report = json.loads(paths['gate_report'].read_text(encoding='utf-8'))
    dense = json.loads(DENSE.read_text(encoding='utf-8'))
    saved = torch.load(paths['gate'], map_location='cpu', weights_only=True)
    backbone = {key: hashes[key] for key in ('base', 'layer6', 'layer12')}
    if (hashes['base'] != base.WEIGHT_SHA or hashes['gate'] != gate_report['gate_sha256']
            or saved['source_sha256'] != backbone or dense['source_sha256'] != backbone
            or saved['feature'] != 'early_mean'):
        raise ValueError('Gate and router provenance mismatch')
    threshold = saved['threshold']
    route_threshold = dense['results']['early_mean']['fixed_gate']['threshold']
    dense_rows = dense['results']['early_mean']['rows']
    if [(r['question'], r['expected']) for r in dense_rows] != list(NEW_QUERIES):
        raise ValueError('Query and recorded routing rows do not match')
    tokenizer = base.AutoTokenizer.from_pretrained(base.MODEL, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = 'right'
    model = load_full_streamed(skip_replaced=(6, 12)).eval()
    for index in (6, 12):
        model.model.layers[index] = _load_candidate(paths[f'layer{index}'], index, model).eval()
    gate = nn.Linear(model.config.hidden_size, 1).eval()
    gate.load_state_dict(saved['state'], strict=True)
    rows = []
    with torch.inference_mode():
        for old in dense_rows:
            inputs = tokenizer(old['question'], return_tensors='pt', add_special_tokens=False).to('cuda')
            output = model.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
            feature = F.normalize(output.hidden_states[1][0].float().mean(0).cpu(), dim=-1)
            probability = float(gate(feature).sigmoid().item())
            accepted = probability >= threshold and old['top_score'] >= route_threshold
            rows.append({**old, 'intent_probability': probability, 'accepted': accepted,
                         'correct_route_and_accept': accepted and old['correct']})
    summary = {'known_cases': sum(row['expected'] is not None for row in rows),
               'correct_route_and_accept': sum(row['correct_route_and_accept'] for row in rows),
               'false_rejects': sum(row['expected'] is not None and not row['accepted'] for row in rows),
               'wrong_route_accepted': sum(row['expected'] is not None and row['accepted'] and not row['correct'] for row in rows),
               'negative_cases': sum(row['expected'] is None for row in rows),
               'false_accepts': sum(row['expected'] is None and row['accepted'] for row in rows),
               'intent_threshold': threshold, 'route_threshold': route_threshold}
    if any(base.sha(path) != hashes[key] for key, path in paths.items()):
        raise ValueError('Protected input changed')
    result = {'summary': summary, 'rows': rows, 'source_sha256': hashes,
              'seconds': time.perf_counter() - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
              'limitations': ['The dense query cases and routing threshold were inspected during development.',
                              'The same test names were used in the gate test split with different wording.',
                              'No generated answer, historical selection or durable memory update.',
                              'Small synthetic audit; no safety or open-world claim.']}
    with OUT.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
